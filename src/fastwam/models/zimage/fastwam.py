from __future__ import annotations

from typing import Any, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.nn.utils.rnn import pad_sequence

from .loader import load_zimage_components
from fastwam.models.wan22.action_dit import ActionDiT
from fastwam.models.wan22.mot import MoT
from fastwam.models.wan22.schedulers.scheduler_continuous import WanContinuousFlowMatchScheduler
from fastwam.utils.logging_config import get_logger

logger = get_logger(__name__)


class ZImageExpert(nn.Module):
    """Z-Image transformer wrapped as a MoT image expert.

    The expert exposes the same high-level split used by FastWAM:
    pre_dit -> MoT mixed transformer layers -> post_dit.
    """

    def __init__(
        self,
        transformer: nn.Module,
        vae: nn.Module,
        freeze_vae: bool = True,
    ):
        super().__init__()
        self.transformer = transformer
        # Keep the frozen VAE out of MoT/optimizer/ZeRO state. It is only used
        # for latent encode/decode and is loaded from `model_id` each run.
        object.__setattr__(self, "vae", vae)
        self.freeze_vae = bool(freeze_vae)
        if self.freeze_vae:
            self.vae.eval()
            self.vae.requires_grad_(False)

        self.blocks = self.transformer.layers
        self.num_heads = int(self.transformer.n_heads)
        self.attn_head_dim = int(self.transformer.dim) // int(self.transformer.n_heads)
        self.hidden_dim = int(self.transformer.dim)
        self.use_gradient_checkpointing = bool(getattr(self.transformer, "gradient_checkpointing", False))

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_vae:
            self.vae.eval()
            self.vae.requires_grad_(False)
        return self

    def requires_grad_(self, requires_grad: bool = True):
        super().requires_grad_(requires_grad)
        if self.freeze_vae:
            self.vae.requires_grad_(False)
        return self

    @property
    def device(self) -> torch.device:
        return next(self.transformer.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.transformer.parameters()).dtype

    def _scale_latents(self, latents: torch.Tensor) -> torch.Tensor:
        shift = 0.0 if self.vae.config.shift_factor is None else self.vae.config.shift_factor
        return (latents - shift) * self.vae.config.scaling_factor

    def _unscale_latents(self, latents: torch.Tensor) -> torch.Tensor:
        shift = 0.0 if self.vae.config.shift_factor is None else self.vae.config.shift_factor
        return (latents / self.vae.config.scaling_factor) + shift

    @torch.no_grad()
    def encode_frames(self, frames: torch.Tensor) -> torch.Tensor:
        frames = frames.to(device=next(self.vae.parameters()).device, dtype=self.vae.dtype)
        posterior = self.vae.encode(frames).latent_dist
        return self._scale_latents(posterior.mode())

    @torch.no_grad()
    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        latents = self._unscale_latents(latents.to(device=next(self.vae.parameters()).device, dtype=self.vae.dtype))
        return self.vae.decode(latents, return_dict=False)[0]

    @staticmethod
    def _apply_z_rope(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", enabled=False):
            x_complex = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
            freqs_cis = freqs_cis.unsqueeze(2)
            x_out = torch.view_as_real(x_complex * freqs_cis).flatten(3)
            return x_out.type_as(x)

    def _cap_feats_to_list(
        self,
        cap_feats: torch.Tensor,
        cap_mask: Optional[torch.Tensor],
    ) -> list[torch.Tensor]:
        if cap_feats.ndim != 3:
            raise ValueError(f"`cap_feats` must be [B,L,D], got {tuple(cap_feats.shape)}")
        if cap_feats.shape[-1] != int(self.transformer.config.cap_feat_dim):
            raise ValueError(
                "Z-image caption feature dim mismatch: "
                f"expected {self.transformer.config.cap_feat_dim}, got {cap_feats.shape[-1]}."
            )
        cap_feats = cap_feats.to(device=self.device, dtype=self.dtype)
        if cap_mask is None:
            return [cap_feats[i] for i in range(cap_feats.shape[0])]
        if cap_mask.ndim == 1:
            cap_mask = cap_mask.unsqueeze(0)
        if cap_mask.ndim != 2:
            raise ValueError(f"`cap_mask` must be [B,L], got {tuple(cap_mask.shape)}")
        cap_mask = cap_mask.to(device=self.device, dtype=torch.bool)
        out = [cap_feats[i][cap_mask[i]] for i in range(cap_feats.shape[0])]
        if any(item.numel() == 0 for item in out):
            raise ValueError("Z-image caption features contain an empty sequence after masking.")
        return out

    def pre_dit(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        cap_feats: torch.Tensor,
        cap_mask: Optional[torch.Tensor] = None,
        patch_size: int = 2,
        f_patch_size: int = 1,
    ) -> dict[str, Any]:
        if latents.ndim != 5:
            raise ValueError(f"`latents` must be [B,C,F,H,W], got {tuple(latents.shape)}")
        if int(latents.shape[1]) != int(self.transformer.in_channels):
            raise ValueError(
                f"Z-image latent channels must be {self.transformer.in_channels}, got {latents.shape[1]}"
            )
        latents = latents.to(device=self.device, dtype=self.dtype)
        timestep = timestep.to(device=self.device, dtype=self.dtype)
        cap_feats_list = self._cap_feats_to_list(cap_feats, cap_mask)

        t = self.transformer.t_embedder(timestep * self.transformer.t_scale)
        image_list = list(latents.unbind(dim=0))
        (
            image_patches,
            cap_feats_padded,
            image_size,
            image_pos_ids,
            cap_pos_ids,
            image_pad_mask,
            cap_pad_mask,
        ) = self.transformer.patchify_and_embed(
            image_list,
            cap_feats_list,
            patch_size=patch_size,
            f_patch_size=f_patch_size,
        )

        image_item_lens = [len(item) for item in image_patches]
        cap_item_lens = [len(item) for item in cap_feats_padded]
        image_tokens = torch.cat(image_patches, dim=0)
        image_tokens = self.transformer.all_x_embedder[f"{patch_size}-{f_patch_size}"](image_tokens)
        adaln_input = t.type_as(image_tokens)
        image_tokens[torch.cat(image_pad_mask)] = self.transformer.x_pad_token
        image_tokens = list(image_tokens.split(image_item_lens, dim=0))
        image_freqs = list(
            self.transformer.rope_embedder(torch.cat(image_pos_ids, dim=0)).split(
                [len(item) for item in image_pos_ids],
                dim=0,
            )
        )
        image_tokens = pad_sequence(image_tokens, batch_first=True, padding_value=0.0)
        image_freqs = pad_sequence(image_freqs, batch_first=True, padding_value=0.0)
        image_freqs = image_freqs[:, : image_tokens.shape[1]]
        image_attn_mask = torch.zeros(
            (latents.shape[0], max(image_item_lens)),
            dtype=torch.bool,
            device=self.device,
        )
        for i, seq_len in enumerate(image_item_lens):
            image_attn_mask[i, :seq_len] = True

        for layer in self.transformer.noise_refiner:
            image_tokens = layer(image_tokens, image_attn_mask, image_freqs, adaln_input)

        cap_tokens = torch.cat(cap_feats_padded, dim=0)
        cap_tokens = self.transformer.cap_embedder(cap_tokens)
        cap_tokens[torch.cat(cap_pad_mask)] = self.transformer.cap_pad_token
        cap_tokens = list(cap_tokens.split(cap_item_lens, dim=0))
        cap_freqs = list(
            self.transformer.rope_embedder(torch.cat(cap_pos_ids, dim=0)).split(
                [len(item) for item in cap_pos_ids],
                dim=0,
            )
        )
        cap_tokens = pad_sequence(cap_tokens, batch_first=True, padding_value=0.0)
        cap_freqs = pad_sequence(cap_freqs, batch_first=True, padding_value=0.0)
        cap_freqs = cap_freqs[:, : cap_tokens.shape[1]]
        cap_attn_mask = torch.zeros(
            (latents.shape[0], max(cap_item_lens)),
            dtype=torch.bool,
            device=self.device,
        )
        for i, seq_len in enumerate(cap_item_lens):
            cap_attn_mask[i, :seq_len] = True

        for layer in self.transformer.context_refiner:
            cap_tokens = layer(cap_tokens, cap_attn_mask, cap_freqs)

        unified_tokens = []
        unified_freqs = []
        for i in range(latents.shape[0]):
            image_len = image_item_lens[i]
            cap_len = cap_item_lens[i]
            unified_tokens.append(torch.cat([image_tokens[i, :image_len], cap_tokens[i, :cap_len]], dim=0))
            unified_freqs.append(torch.cat([image_freqs[i, :image_len], cap_freqs[i, :cap_len]], dim=0))
        unified_lens = [len(item) for item in unified_tokens]
        tokens = pad_sequence(unified_tokens, batch_first=True, padding_value=0.0)
        freqs = pad_sequence(unified_freqs, batch_first=True, padding_value=0.0)
        freqs = freqs[:, : tokens.shape[1]]

        return {
            "tokens": tokens,
            "freqs": freqs,
            "t_mod": adaln_input,
            "context": None,
            "context_mask": None,
            "meta": {
                "image_size": image_size,
                "image_item_lens": image_item_lens,
                "cap_item_lens": cap_item_lens,
                "unified_lens": unified_lens,
                "patch_size": patch_size,
                "f_patch_size": f_patch_size,
            },
        }

    def build_mot_attention_io(
        self,
        layer_idx: int | None,
        block,
        x: torch.Tensor,
        freqs: torch.Tensor,
        t_mod: torch.Tensor,
    ):
        del layer_idx
        scale_msa, gate_msa, scale_mlp, gate_mlp = block.adaLN_modulation[0](t_mod).unsqueeze(1).chunk(4, dim=2)
        gate_msa = gate_msa.tanh()
        gate_mlp = gate_mlp.tanh()
        scale_msa = 1.0 + scale_msa
        scale_mlp = 1.0 + scale_mlp

        attn_input = block.attention_norm1(x) * scale_msa
        attn = block.attention
        q = attn.to_q(attn_input).unflatten(-1, (attn.n_heads, -1))
        k = attn.to_k(attn_input).unflatten(-1, (attn.n_kv_heads, -1))
        v = attn.to_v(attn_input).unflatten(-1, (attn.n_kv_heads, -1))
        if attn.norm_q is not None:
            q = attn.norm_q(q)
        if attn.norm_k is not None:
            k = attn.norm_k(k)
        q = self._apply_z_rope(q, freqs)
        k = self._apply_z_rope(k, freqs)
        q = q.flatten(2, 3)
        k = k.flatten(2, 3)
        v = v.flatten(2, 3)
        return (
            q,
            k,
            v,
            x,
            gate_msa,
            scale_mlp,
            scale_mlp,
            gate_mlp,
            bool(getattr(self.transformer, "gradient_checkpointing", False)),
        )

    def apply_mot_post_block(
        self,
        block,
        residual_x: torch.Tensor,
        mixed_attn_out: torch.Tensor,
        gate_msa: torch.Tensor,
        shift_mlp: torch.Tensor,
        scale_mlp: torch.Tensor,
        gate_mlp: torch.Tensor,
        context_payload: Optional[dict],
    ) -> torch.Tensor:
        del shift_mlp, context_payload
        attn_out = block.attention.to_out[0](mixed_attn_out)
        if len(block.attention.to_out) > 1:
            attn_out = block.attention.to_out[1](attn_out)
        x = residual_x + gate_msa * block.attention_norm2(attn_out)
        x = x + gate_mlp * block.ffn_norm2(block.feed_forward(block.ffn_norm1(x) * scale_mlp))
        return x

    def post_dit(self, tokens: torch.Tensor, pre_state: dict[str, Any]) -> torch.Tensor:
        meta = pre_state["meta"]
        patch_size = int(meta["patch_size"])
        f_patch_size = int(meta["f_patch_size"])
        adaln_input = pre_state["t_mod"]
        item_lens = meta["unified_lens"]
        tokens_list = [tokens[i, : item_lens[i]] for i in range(tokens.shape[0])]
        final = self.transformer.all_final_layer[f"{patch_size}-{f_patch_size}"](tokens, adaln_input)
        final_list = [final[i, : item_lens[i]] for i in range(final.shape[0])]
        del tokens_list
        latents_list = self.transformer.unpatchify(
            final_list,
            meta["image_size"],
            patch_size=patch_size,
            f_patch_size=f_patch_size,
        )
        return torch.stack(latents_list, dim=0)


class ZImageFastWAM(nn.Module):
    """Z-Image image expert + action expert with MoT mixed attention."""

    def __init__(
        self,
        image_expert: ZImageExpert,
        action_expert: ActionDiT,
        mot: MoT,
        proprio_dim: Optional[int] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        image_train_shift: float = 6.0,
        image_infer_shift: float = 6.0,
        image_num_train_timesteps: int = 1000,
        loss_lambda_image: float = 1.0,
        loss_lambda_action: float = 1.0,
    ):
        super().__init__()
        self.video_expert = image_expert
        self.image_expert = image_expert
        self.action_expert = action_expert
        self.mot = mot
        self.dit = self.mot
        self.text_dim = int(action_expert.text_dim)
        self.proprio_dim = None if proprio_dim is None else int(proprio_dim)
        if self.proprio_dim is not None:
            self.proprio_encoder = nn.Linear(self.proprio_dim, self.text_dim).to(torch_dtype)
        else:
            self.proprio_encoder = None

        self.train_image_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=image_num_train_timesteps,
            shift=image_train_shift,
        )
        self.infer_image_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=image_num_train_timesteps,
            shift=image_infer_shift,
        )
        self.train_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_train_shift,
        )
        self.infer_action_scheduler = WanContinuousFlowMatchScheduler(
            num_train_timesteps=action_num_train_timesteps,
            shift=action_infer_shift,
        )
        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.loss_lambda_image = float(loss_lambda_image)
        self.loss_lambda_action = float(loss_lambda_action)
        self.to(self.device)

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        action_dit_config: dict[str, Any],
        action_dit_pretrained_path: str | None = None,
        skip_dit_load_from_pretrain: bool = False,
        zero_init_action_head: bool = False,
        zimage_backend: str = "mot",
        proprio_dim: Optional[int] = None,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        mot_checkpoint_mixed_attn: bool = True,
        action_train_shift: float = 5.0,
        action_infer_shift: float = 5.0,
        action_num_train_timesteps: int = 1000,
        image_train_shift: float = 6.0,
        image_infer_shift: float = 6.0,
        image_num_train_timesteps: int = 1000,
        loss_lambda_image: float = 1.0,
        loss_lambda_action: float = 1.0,
    ) -> "ZImageFastWAM":
        if str(zimage_backend) != "mot":
            raise ValueError(f"Unsupported zimage_backend={zimage_backend!r}; expected 'mot'.")
        zimage_components = load_zimage_components(
            model_id=model_id,
            device=device,
            torch_dtype=torch_dtype,
        )
        image_expert = ZImageExpert(
            transformer=zimage_components.transformer,
            vae=zimage_components.vae,
        )
        # MoT concatenates per-expert Q/K/V tensors, so the attention projection
        # size must match. The expert hidden sizes can differ, as in Wan FastWAM.
        if int(action_dit_config.get("num_layers")) != len(image_expert.blocks):
            raise ValueError(
                "ActionDiT num_layers must match Z-Image layers for MoT: "
                f"{action_dit_config.get('num_layers')} vs {len(image_expert.blocks)}"
            )
        if int(action_dit_config.get("num_heads")) != int(image_expert.num_heads):
            raise ValueError(
                "ActionDiT num_heads must match Z-Image heads for MoT: "
                f"{action_dit_config.get('num_heads')} vs {image_expert.num_heads}"
            )
        if int(action_dit_config.get("attn_head_dim")) != int(image_expert.attn_head_dim):
            raise ValueError(
                "ActionDiT attn_head_dim must match Z-Image head dim for MoT: "
                f"{action_dit_config.get('attn_head_dim')} vs {image_expert.attn_head_dim}"
            )
        action_expert = ActionDiT.from_pretrained(
            action_dit_config=action_dit_config,
            action_dit_pretrained_path=action_dit_pretrained_path,
            skip_dit_load_from_pretrain=skip_dit_load_from_pretrain,
            device=device,
            torch_dtype=torch_dtype,
        )
        if zero_init_action_head:
            nn.init.zeros_(action_expert.head.weight)
            if action_expert.head.bias is not None:
                nn.init.zeros_(action_expert.head.bias)
            logger.info("Zero-initialized ActionDiT output head.")
        mot = MoT(
            mixtures={"video": image_expert, "action": action_expert},
            mot_checkpoint_mixed_attn=mot_checkpoint_mixed_attn,
        )
        model = cls(
            image_expert=image_expert,
            action_expert=action_expert,
            mot=mot,
            proprio_dim=proprio_dim,
            device=device,
            torch_dtype=torch_dtype,
            action_train_shift=action_train_shift,
            action_infer_shift=action_infer_shift,
            action_num_train_timesteps=action_num_train_timesteps,
            image_train_shift=image_train_shift,
            image_infer_shift=image_infer_shift,
            image_num_train_timesteps=image_num_train_timesteps,
            loss_lambda_image=loss_lambda_image,
            loss_lambda_action=loss_lambda_action,
        )
        model.model_paths = {
            "zimage": model_id,
            "zimage_backend": zimage_backend,
            "zimage_transformer": zimage_components.transformer_path,
            "zimage_vae": zimage_components.vae_path,
            "action_dit_backbone": (
                "SKIPPED_PRETRAIN" if skip_dit_load_from_pretrain else action_dit_pretrained_path
            ),
            "zero_init_action_head": bool(zero_init_action_head),
        }
        return model

    @torch.no_grad()
    def encode_prompt(self, prompt: Union[str, Sequence[str]]):
        del prompt
        raise NotImplementedError(
            "ZImageFastWAM requires precomputed Qwen3 text embeddings. "
            "Pass `context/context_mask` or use dataset-provided `z_context/z_context_mask`."
        )

    def _append_proprio_to_context(
        self,
        context: torch.Tensor,
        context_mask: torch.Tensor,
        proprio: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.proprio_encoder is None or proprio is None:
            return context, context_mask
        if proprio.ndim != 2:
            raise ValueError(f"`proprio` must be 2D [B,D], got {tuple(proprio.shape)}")
        if proprio.shape[1] != self.proprio_dim:
            raise ValueError(f"`proprio` last dim must be {self.proprio_dim}, got {proprio.shape[1]}")
        proprio_token = self.proprio_encoder(proprio.to(device=self.device, dtype=context.dtype)).unsqueeze(1)
        proprio_mask = torch.ones((context.shape[0], 1), device=context.device, dtype=torch.bool)
        return torch.cat([context, proprio_token], dim=1), torch.cat([context_mask, proprio_mask], dim=1)

    def _prepare_context(
        self,
        prompt: Optional[Union[str, Sequence[str]]],
        context: Optional[torch.Tensor],
        context_mask: Optional[torch.Tensor],
        proprio: Optional[torch.Tensor],
        batch_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if prompt is not None and (context is not None or context_mask is not None):
            raise ValueError("`prompt` and `context/context_mask` are mutually exclusive.")
        if context is None and context_mask is None:
            context, context_mask = self.encode_prompt([""] * batch_size if prompt is None else prompt)
        else:
            if context is None or context_mask is None:
                raise ValueError("`context` and `context_mask` must be both provided together.")
            if context.ndim == 2:
                context = context.unsqueeze(0)
            if context_mask.ndim == 1:
                context_mask = context_mask.unsqueeze(0)
            context = context.to(device=self.device, dtype=self.torch_dtype)
            context_mask = context_mask.to(device=self.device, dtype=torch.bool)
        if context.shape[0] == 1 and batch_size > 1:
            context = context.expand(batch_size, -1, -1)
            context_mask = context_mask.expand(batch_size, -1)
        if context.shape[2] != self.text_dim:
            raise ValueError(f"Context dim must be {self.text_dim}, got {context.shape[2]}")
        return self._append_proprio_to_context(context, context_mask, proprio)

    @staticmethod
    def _frame_tensor_to_pil(frame: torch.Tensor) -> Image.Image:
        frame = frame.detach().float().clamp(-1.0, 1.0).to(device="cpu")
        arr = ((frame + 1.0) * 127.5).to(torch.uint8).permute(1, 2, 0).numpy()
        return Image.fromarray(arr)

    @torch.no_grad()
    def _encode_video_latents(self, video_tensor: torch.Tensor, tiled: bool = False):
        del tiled
        batch, channels, frames, height, width = video_tensor.shape
        flat = video_tensor.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, height, width)
        latents = self.image_expert.encode_frames(flat)
        _, latent_channels, latent_h, latent_w = latents.shape
        return latents.reshape(batch, frames, latent_channels, latent_h, latent_w).permute(0, 2, 1, 3, 4)

    @torch.no_grad()
    def _decode_latents(self, latents: torch.Tensor, tiled: bool = False):
        del tiled
        if latents.ndim != 5 or latents.shape[0] != 1:
            raise ValueError(f"`latents` must be [1,C,T,H,W], got {tuple(latents.shape)}")
        flat = latents[0].permute(1, 0, 2, 3)
        frames = self.image_expert.decode_latents(flat)
        return [self._frame_tensor_to_pil(frame) for frame in frames]

    @torch.no_grad()
    def _encode_input_image_latents_tensor(self, input_image: torch.Tensor):
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        return self.image_expert.encode_frames(input_image.to(device=self.device, dtype=self.torch_dtype))

    @staticmethod
    def _build_mot_attention_mask(
        video_seq_len: int,
        action_seq_len: int,
        device: torch.device,
    ) -> torch.Tensor:
        total = video_seq_len + action_seq_len
        mask = torch.zeros((total, total), dtype=torch.bool, device=device)
        mask[:video_seq_len, :video_seq_len] = True
        mask[video_seq_len:, :total] = True
        return mask

    def training_loss(self, sample, tiled: bool = False):
        del tiled
        video = sample["video"]
        if video.ndim != 5 or video.shape[1] != 3 or video.shape[2] != 2:
            raise ValueError(f"`sample['video']` must be [B,3,2,H,W], got {tuple(video.shape)}")
        action = sample["action"]
        if action.ndim != 3:
            raise ValueError(f"`sample['action']` must be [B,T,D], got {tuple(action.shape)}")
        batch_size = int(video.shape[0])
        current_frame = video[:, :, 0].to(device=self.device, dtype=self.torch_dtype)
        target_frame = video[:, :, 1].to(device=self.device, dtype=self.torch_dtype)
        action = action.to(device=self.device, dtype=self.torch_dtype)
        raw_context = sample.get("z_context", sample.get("context", None))
        raw_context_mask = sample.get("z_context_mask", sample.get("context_mask", None))
        if raw_context is None or raw_context_mask is None:
            raise ValueError("ZImageFastWAM requires `z_context/z_context_mask` from precomputed Qwen3 cache.")
        proprio = sample.get("proprio", None)
        if proprio is not None:
            proprio = proprio[:, 0].to(device=self.device, dtype=self.torch_dtype)
        context, context_mask = self._prepare_context(
            prompt=None,
            context=raw_context,
            context_mask=raw_context_mask,
            proprio=proprio,
            batch_size=batch_size,
        )
        z_cap_len = raw_context.shape[1]
        z_cap_feats = context[:, :z_cap_len]
        z_cap_mask = context_mask[:, :z_cap_len]

        with torch.no_grad():
            current_latents = self.image_expert.encode_frames(current_frame)
            target_latents = self.image_expert.encode_frames(target_frame)
        noise_video = torch.randn_like(target_latents)
        timestep_video = self.train_image_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=target_latents.dtype,
        )
        noisy_future = self.train_image_scheduler.add_noise(target_latents, noise_video, timestep_video)
        image_latents = torch.stack([current_latents, noisy_future], dim=2)
        sigma = timestep_video / float(self.train_image_scheduler.num_train_timesteps)
        zimage_timestep = (1.0 - sigma).to(device=self.device, dtype=target_latents.dtype)
        video_pre = self.image_expert.pre_dit(
            latents=image_latents,
            timestep=zimage_timestep,
            cap_feats=z_cap_feats,
            cap_mask=z_cap_mask,
        )

        noise_action = torch.randn_like(action)
        timestep_action = self.train_action_scheduler.sample_training_t(
            batch_size=batch_size,
            device=self.device,
            dtype=action.dtype,
        )
        noisy_action = self.train_action_scheduler.add_noise(action, noise_action, timestep_action)
        target_action = self.train_action_scheduler.training_target(action, noise_action, timestep_action)
        action_pre = self.action_expert.pre_dit(
            action_tokens=noisy_action,
            timestep=timestep_action,
            context=context,
            context_mask=context_mask,
        )
        attention_mask = self._build_mot_attention_mask(
            video_seq_len=video_pre["tokens"].shape[1],
            action_seq_len=action_pre["tokens"].shape[1],
            device=video_pre["tokens"].device,
        )
        tokens_out = self.mot(
            embeds_all={"video": video_pre["tokens"], "action": action_pre["tokens"]},
            attention_mask=attention_mask,
            freqs_all={"video": video_pre["freqs"], "action": action_pre["freqs"]},
            context_all={
                "video": None,
                "action": {"context": action_pre["context"], "mask": action_pre["context_mask"]},
            },
            t_mod_all={"video": video_pre["t_mod"], "action": action_pre["t_mod"]},
        )
        pred_video = self.image_expert.post_dit(tokens_out["video"], video_pre)
        pred_future = pred_video[:, :, 1]
        target_future = target_latents - noise_video
        image_loss_token = F.mse_loss(pred_future.float(), target_future.float(), reduction="none").mean(dim=(1, 2, 3))
        image_weight = self.train_image_scheduler.training_weight(timestep_video).to(
            device=image_loss_token.device,
            dtype=image_loss_token.dtype,
        )
        loss_image = (image_loss_token * image_weight).mean()

        pred_action = self.action_expert.post_dit(tokens_out["action"], action_pre)
        action_loss_token = F.mse_loss(pred_action.float(), target_action.float(), reduction="none").mean(dim=2)
        action_is_pad = sample.get("action_is_pad", None)
        if action_is_pad is not None:
            valid = (~action_is_pad.to(device=self.device, dtype=torch.bool)).to(dtype=action_loss_token.dtype)
            valid_sum = valid.sum(dim=1).clamp(min=1.0)
            action_loss_per_sample = (action_loss_token * valid).sum(dim=1) / valid_sum
        else:
            action_loss_per_sample = action_loss_token.mean(dim=1)
        action_weight = self.train_action_scheduler.training_weight(timestep_action).to(
            device=action_loss_per_sample.device,
            dtype=action_loss_per_sample.dtype,
        )
        loss_action = (action_loss_per_sample * action_weight).mean()
        loss_total = self.loss_lambda_image * loss_image + self.loss_lambda_action * loss_action
        return loss_total, {
            "loss_image": self.loss_lambda_image * float(loss_image.detach().item()),
            "loss_action": self.loss_lambda_action * float(loss_action.detach().item()),
        }

    @torch.no_grad()
    def infer_action(
        self,
        prompt: Optional[str],
        input_image: torch.Tensor,
        action_horizon: int,
        proprio: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        context_mask: Optional[torch.Tensor] = None,
        negative_prompt: Optional[str] = None,
        text_cfg_scale: float = 1.0,
        num_inference_steps: int = 20,
        sigma_shift: Optional[float] = None,
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        tiled: bool = False,
    ) -> dict[str, Any]:
        del negative_prompt, text_cfg_scale, tiled
        self.eval()
        if input_image.ndim == 3:
            input_image = input_image.unsqueeze(0)
        input_image = input_image.to(device=self.device, dtype=self.torch_dtype)
        batch_size = int(input_image.shape[0])
        if proprio is not None:
            if proprio.ndim == 1:
                proprio = proprio.unsqueeze(0)
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)
        context, context_mask = self._prepare_context(
            prompt=prompt,
            context=context,
            context_mask=context_mask,
            proprio=proprio,
            batch_size=batch_size,
        )
        z_cap_len = context.shape[1]
        if self.proprio_encoder is not None and proprio is not None:
            z_cap_len -= 1
        if z_cap_len <= 0:
            raise ValueError("Z-Image caption context is empty after removing proprio token.")
        current_latents = self.image_expert.encode_frames(input_image)
        zero_future = torch.zeros_like(current_latents)
        image_latents = torch.stack([current_latents, zero_future], dim=2)
        zimage_timestep = torch.zeros((batch_size,), device=self.device, dtype=current_latents.dtype)
        video_pre = self.image_expert.pre_dit(
            latents=image_latents,
            timestep=zimage_timestep,
            cap_feats=context[:, :z_cap_len],
            cap_mask=context_mask[:, :z_cap_len],
        )
        video_attention_mask = torch.ones(
            (video_pre["tokens"].shape[1], video_pre["tokens"].shape[1]),
            device=self.device,
            dtype=torch.bool,
        )
        video_kv_cache = self.mot.prefill_video_cache(
            video_tokens=video_pre["tokens"],
            video_freqs=video_pre["freqs"],
            video_t_mod=video_pre["t_mod"],
            video_context_payload=None,
            video_attention_mask=video_attention_mask,
        )

        generator = None if seed is None else torch.Generator(device=rand_device).manual_seed(seed)
        latents_action = torch.randn(
            (batch_size, int(action_horizon), self.action_expert.action_dim),
            generator=generator,
            device=rand_device,
            dtype=torch.float32,
        ).to(device=self.device, dtype=self.torch_dtype)
        infer_timesteps, infer_deltas = self.infer_action_scheduler.build_inference_schedule(
            num_inference_steps=num_inference_steps,
            device=self.device,
            dtype=latents_action.dtype,
            shift_override=sigma_shift,
        )
        for step_t, step_delta in zip(infer_timesteps, infer_deltas):
            timestep_action = step_t.expand(batch_size).to(device=self.device, dtype=latents_action.dtype)
            action_pre = self.action_expert.pre_dit(
                action_tokens=latents_action,
                timestep=timestep_action,
                context=context,
                context_mask=context_mask,
            )
            attention_mask = self._build_mot_attention_mask(
                video_seq_len=video_pre["tokens"].shape[1],
                action_seq_len=action_pre["tokens"].shape[1],
                device=self.device,
            )
            pred_action = self.mot.forward_action_with_video_cache(
                action_tokens=action_pre["tokens"],
                action_freqs=action_pre["freqs"],
                action_t_mod=action_pre["t_mod"],
                action_context_payload={"context": action_pre["context"], "mask": action_pre["context_mask"]},
                video_kv_cache=video_kv_cache,
                attention_mask=attention_mask,
                video_seq_len=video_pre["tokens"].shape[1],
            )
            pred_action = self.action_expert.post_dit(pred_action, action_pre)
            latents_action = self.infer_action_scheduler.step(pred_action, step_delta, latents_action)
        action = latents_action.detach().to(device="cpu", dtype=torch.float32)
        if action.shape[0] == 1:
            action = action[0]
        return {"action": action}

    @torch.no_grad()
    def infer(self, *args, **kwargs):
        kwargs = dict(kwargs)
        for ignored_key in (
            "num_frames",
            "action",
            "action_cfg_scale",
            "height",
            "width",
            "guidance_scale",
            "video_cfg_scale",
            "return_latents",
        ):
            kwargs.pop(ignored_key, None)
        action_out = self.infer_action(*args, **kwargs)
        input_image = kwargs.get("input_image", args[1] if len(args) > 1 else None)
        if input_image is not None:
            if input_image.ndim == 3:
                image_bchw = input_image.unsqueeze(0)
            else:
                image_bchw = input_image
            action_out["video"] = [self._frame_tensor_to_pil(image_bchw[0]), self._frame_tensor_to_pil(image_bchw[0])]
        return action_out

    def save_checkpoint(self, path, optimizer=None, step=None):
        payload = {"dit": self.dit.state_dict(), "step": step, "torch_dtype": str(self.torch_dtype)}
        if self.proprio_encoder is not None:
            payload["proprio_encoder"] = self.proprio_encoder.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def load_checkpoint(self, path, optimizer=None):
        payload = torch.load(path, map_location="cpu")
        key = "dit" if "dit" in payload else "mot"
        if key not in payload:
            raise ValueError(f"Checkpoint missing `dit` weights: {path}")
        self.dit.load_state_dict(payload[key], strict=False)
        if self.proprio_encoder is not None and "proprio_encoder" in payload:
            self.proprio_encoder.load_state_dict(payload["proprio_encoder"], strict=True)
        if optimizer is not None and "optimizer" in payload:
            optimizer.load_state_dict(payload["optimizer"])
        return payload

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
