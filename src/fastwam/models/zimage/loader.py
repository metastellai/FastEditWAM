from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from fastwam.models.wan22.helpers.io import ModelConfig, load_state_dict
from fastwam.utils.logging_config import get_logger

from .autoencoder import AutoencoderKL
from .transformer import ZImageTransformer2DModel

logger = get_logger(__name__)


@dataclass
class ZImageLoadedComponents:
    transformer: ZImageTransformer2DModel
    vae: AutoencoderKL
    transformer_path: str | list[str]
    vae_path: str | list[str]
    transformer_config_path: str
    vae_config_path: str


def _resolve_model_root(model_id: str) -> Path:
    candidate = Path(model_id).expanduser()
    if candidate.exists():
        return candidate
    cfg = ModelConfig(model_id=model_id, origin_file_pattern="")
    cfg.download_if_necessary()
    if isinstance(cfg.path, list):
        return Path(cfg.path[0]).parent
    return Path(str(cfg.path))


def _read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _filter_constructor_config(config: dict[str, Any], allowed: set[str]) -> dict[str, Any]:
    return {key: value for key, value in config.items() if key in allowed}


def _load_module_state(module: torch.nn.Module, paths, torch_dtype: torch.dtype, label: str):
    state_dict = load_state_dict(paths, torch_dtype=torch_dtype, device="cpu")
    missing, unexpected = module.load_state_dict(state_dict, strict=True)
    if missing or unexpected:
        raise ValueError(f"{label} state mismatch: missing={missing}, unexpected={unexpected}")


def _glob_required(root: Path, pattern: str, label: str) -> list[str]:
    paths = sorted(str(path) for path in root.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"Missing {label} weights under {root} matching {pattern!r}")
    return paths


def load_zimage_components(
    model_id: str = "checkpoints/Z-Image",
    device: str = "cuda",
    torch_dtype: torch.dtype = torch.bfloat16,
) -> ZImageLoadedComponents:
    logger.info("Loading Z-Image components...")
    start = time.time()
    root = _resolve_model_root(model_id)

    transformer_dir = root / "transformer"
    vae_dir = root / "vae"
    transformer_config_path = transformer_dir / "config.json"
    vae_config_path = vae_dir / "config.json"
    if not transformer_config_path.exists():
        raise FileNotFoundError(f"Missing Z-Image transformer config: {transformer_config_path}")
    if not vae_config_path.exists():
        raise FileNotFoundError(f"Missing Z-Image VAE config: {vae_config_path}")

    transformer_config = _read_json(transformer_config_path)
    vae_config = _read_json(vae_config_path)

    transformer_allowed = {
        "all_patch_size",
        "all_f_patch_size",
        "in_channels",
        "dim",
        "n_layers",
        "n_refiner_layers",
        "n_heads",
        "n_kv_heads",
        "norm_eps",
        "qk_norm",
        "cap_feat_dim",
        "rope_theta",
        "t_scale",
        "axes_dims",
        "axes_lens",
    }
    vae_allowed = {
        "in_channels",
        "out_channels",
        "down_block_types",
        "up_block_types",
        "block_out_channels",
        "layers_per_block",
        "act_fn",
        "latent_channels",
        "norm_num_groups",
        "sample_size",
        "scaling_factor",
        "shift_factor",
        "force_upcast",
        "use_quant_conv",
        "use_post_quant_conv",
        "mid_block_add_attention",
    }

    transformer = ZImageTransformer2DModel(
        **_filter_constructor_config(transformer_config, transformer_allowed)
    )
    vae = AutoencoderKL(**_filter_constructor_config(vae_config, vae_allowed))

    transformer_paths = _glob_required(transformer_dir, "diffusion_pytorch_model*.safetensors", "transformer")
    transformer_paths = [
        path for path in transformer_paths if not path.endswith(".index.json")
    ]
    vae_paths = _glob_required(vae_dir, "diffusion_pytorch_model*.safetensors", "VAE")
    vae_paths = [path for path in vae_paths if not path.endswith(".index.json")]

    _load_module_state(transformer, transformer_paths, torch_dtype=torch_dtype, label="Z-Image transformer")
    _load_module_state(vae, vae_paths, torch_dtype=torch_dtype, label="Z-Image VAE")

    transformer = transformer.to(device=device, dtype=torch_dtype)
    vae = vae.to(device=device, dtype=torch_dtype)
    vae.eval()
    vae.requires_grad_(False)

    logger.info("Finished loading Z-Image components in %.2f seconds.", time.time() - start)
    return ZImageLoadedComponents(
        transformer=transformer,
        vae=vae,
        transformer_path=transformer_paths,
        vae_path=vae_paths,
        transformer_config_path=str(transformer_config_path),
        vae_config_path=str(vae_config_path),
    )
