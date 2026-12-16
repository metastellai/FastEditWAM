import hashlib
import json
import logging
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import hydra
import torch
from omegaconf import DictConfig, ListConfig
from packaging.version import Version
from tqdm import tqdm
import transformers
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from fastwam.datasets.lerobot.robot_video_dataset import DEFAULT_PROMPT
from fastwam.utils.config_resolvers import register_default_resolvers
from fastwam.utils.logging_config import get_logger, setup_logging

register_default_resolvers()
logger = get_logger(__name__)

DEFAULT_MODEL_ID = "checkpoints/Z-Image"
DEFAULT_CONTEXT_LEN = 256
DEFAULT_BATCH_SIZE = 4
MIN_TRANSFORMERS_VERSION = "4.51.0"


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "yes", "y"}:
            return True
        if text in {"0", "false", "no", "n"}:
            return False
    raise ValueError(f"Cannot parse bool value: {value}")


def _iter_dataset_nodes(node: Any, path: str = "data"):
    if isinstance(node, DictConfig):
        if "dataset_dirs" in node and node.get("dataset_dirs") is not None:
            yield path, node
        for key, value in node.items():
            yield from _iter_dataset_nodes(value, f"{path}.{key}")
    elif isinstance(node, ListConfig):
        for idx, value in enumerate(node):
            yield from _iter_dataset_nodes(value, f"{path}[{idx}]")


def _collect_dataset_settings(data_cfg: DictConfig):
    dataset_dirs: list[str] = []
    cache_dirs: list[Path] = []
    context_lens = set()

    for node_path, node in _iter_dataset_nodes(data_cfg, path="data"):
        raw_dirs = node.get("dataset_dirs")
        if raw_dirs is None:
            continue

        cache_dir = node.get("z_text_embedding_cache_dir")
        if cache_dir is None or not str(cache_dir).strip():
            logger.info("Skipping dataset node `%s`: no z_text_embedding_cache_dir.", node_path)
            continue

        for ds in [str(Path(str(item)).expanduser()) for item in raw_dirs]:
            if ds not in dataset_dirs:
                dataset_dirs.append(ds)

        cache_dir_path = Path(str(cache_dir)).expanduser()
        if cache_dir_path not in cache_dirs:
            cache_dirs.append(cache_dir_path)

        context_len = node.get("z_context_len", DEFAULT_CONTEXT_LEN)
        context_lens.add(int(context_len))
        logger.info("Discovered Z-image dataset node `%s` with %d dataset_dirs.", node_path, len(raw_dirs))

    return dataset_dirs, cache_dirs, context_lens


def _resolve_context_len(context_lens: set[int]) -> int:
    if not context_lens:
        return DEFAULT_CONTEXT_LEN
    if len(context_lens) != 1:
        raise ValueError(
            f"Found multiple z_context_len values in data config: {sorted(context_lens)}. "
            "Please keep them consistent."
        )
    return next(iter(context_lens))


def _read_unique_prompts(dataset_dirs: list[str]) -> list[str]:
    prompts: list[str] = []
    seen = set()
    for ds_dir in dataset_dirs:
        tasks_path = Path(ds_dir) / "meta" / "tasks.jsonl"
        if not tasks_path.exists():
            raise FileNotFoundError(f"Missing tasks file: {tasks_path}")
        with tasks_path.open("r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                if "task" not in record:
                    raise KeyError(f"Missing `task` field at {tasks_path}:{line_idx}")
                prompt = DEFAULT_PROMPT.format(task=str(record["task"]))
                if prompt not in seen:
                    seen.add(prompt)
                    prompts.append(prompt)
    logger.info("Collected %d unique prompts from %d dataset dirs.", len(prompts), len(dataset_dirs))
    return prompts


def _atomic_torch_save(payload: dict[str, torch.Tensor], output_path: Path):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.parent / f".{output_path.name}.tmp.{uuid.uuid4().hex}"
    torch.save(payload, str(tmp_path))
    os.replace(tmp_path, output_path)


@hydra.main(config_path="../configs", config_name="train", version_base="1.3")
def main(cfg: DictConfig):
    setup_logging(log_level=logging.INFO)
    if Version(transformers.__version__) < Version(MIN_TRANSFORMERS_VERSION):
        raise RuntimeError(
            "Z-Image text encoder uses Qwen3, which requires "
            f"transformers>={MIN_TRANSFORMERS_VERSION}. "
            f"Current transformers=={transformers.__version__}. "
            "Install with: pip install 'transformers>=4.51.0'"
        )
    if cfg.data is None:
        raise ValueError("`cfg.data` is required.")

    model_cfg = cfg.model
    model_id = str(model_cfg.get("model_id", DEFAULT_MODEL_ID)) if model_cfg is not None else DEFAULT_MODEL_ID
    overwrite = _to_bool(cfg.get("overwrite", True))
    batch_size = int(cfg.get("text_embed_batch_size", DEFAULT_BATCH_SIZE))

    dataset_dirs, cache_dirs, context_lens = _collect_dataset_settings(cfg.data)
    if not cache_dirs:
        raise ValueError("No `z_text_embedding_cache_dir` found under `cfg.data`.")
    context_len = _resolve_context_len(context_lens)
    prompts = _read_unique_prompts(dataset_dirs)
    if not prompts:
        logger.warning("No prompts found from tasks.jsonl; nothing to do.")
        return

    model_path = Path(model_id)
    tokenizer_path = model_path / "tokenizer"
    text_encoder_path = model_path / "text_encoder"
    if not tokenizer_path.exists() or not text_encoder_path.exists():
        raise FileNotFoundError(
            f"Expected Z-image tokenizer/text_encoder under {model_path}; "
            f"got tokenizer={tokenizer_path.exists()} text_encoder={text_encoder_path.exists()}"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    logger.info(
        "Loading Z-image text encoder from %s on %s dtype=%s context_len=%d.",
        text_encoder_path,
        device,
        torch_dtype,
        context_len,
    )
    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path), trust_remote_code=True)
    text_encoder = AutoModel.from_pretrained(
        str(text_encoder_path),
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    ).to(device)
    text_encoder.eval()

    stats = {str(cache_dir): {"new": 0, "overwrite": 0, "skip": 0} for cache_dir in cache_dirs}
    with torch.no_grad():
        for start in tqdm(range(0, len(prompts), batch_size), desc="Encoding Z-image prompts", unit="batch"):
            batch_prompts = prompts[start : start + batch_size]
            prompt_items = []
            for prompt in batch_prompts:
                messages = [{"role": "user", "content": prompt}]
                prompt_items.append(
                    tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=True,
                    )
                )
            tokens = tokenizer(
                prompt_items,
                max_length=context_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )
            input_ids = tokens["input_ids"].to(device)
            attention_mask = tokens["attention_mask"].to(device=device, dtype=torch.bool)
            outputs = text_encoder(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            context = outputs.hidden_states[-2]

            for i, prompt in enumerate(batch_prompts):
                hashed = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
                payload = {
                    "context": context[i].detach().to(device="cpu", dtype=torch.bfloat16).contiguous(),
                    "mask": attention_mask[i].detach().to(device="cpu", dtype=torch.bool).contiguous(),
                }
                for cache_dir in cache_dirs:
                    cache_path = cache_dir / f"{hashed}.qwen3_len{context_len}.zimage.pt"
                    key = str(cache_dir)
                    if cache_path.exists() and not overwrite:
                        stats[key]["skip"] += 1
                        continue
                    if cache_path.exists():
                        stats[key]["overwrite"] += 1
                    else:
                        stats[key]["new"] += 1
                    _atomic_torch_save(payload, cache_path)

    for cache_dir in cache_dirs:
        key = str(cache_dir)
        logger.info(
            "Cache dir: %s | new=%d overwrite=%d skip=%d",
            key,
            stats[key]["new"],
            stats[key]["overwrite"],
            stats[key]["skip"],
        )


if __name__ == "__main__":
    main()
