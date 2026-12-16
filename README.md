# FastEditWAM

<p align="center">
  <em>Single-frame visual supervision for efficient action learning</em>
</p>

<p align="center">
  <img src="assets/fasteditwam.png" alt="FastEditWAM overview" width="780"/>
</p>

FastEditWAM is a minimal-change extension of FastWAM for the image editing model [Z-Image](https://github.com/Tongyi-MAI/Z-Image). Predicting multiple feature frames is often unnecessary; a single predicted frame already provides enough visual supervision for action learning, while being much cheaper to train.

Developed concurrently with [ImageWAM](https://arxiv.org/abs/2606.19531). Currently validated on LIBERO with results comparable to FastWAM — the same idea should transfer to real-robot settings.


## Minimal Changes from FastWAM

- Added a Z-image image expert wrapper and local Z-image component loader.
- Added Z-image model configs for full, action-512, and action-1024 variants.
- Added Z-image Qwen3 text embedding precomputation for cached training and evaluation prompts.
- Added LIBERO Z-image task configs that reuse the existing FastWAM training and evaluation entrypoints.

## Repository Layout

```text
configs/
  data/libero_2cam.yaml
  model/zimage_fastwam*.yaml
  task/libero_zimage_action*_2cam224_1e-4.yaml
experiments/libero/
  eval_libero_single.py
  run_libero_manager.py
scripts/
  precompute_zimage_text_embeds.py
  train.py
  train_zero1.sh
src/fastwam/
  models/zimage/
  models/wan22/
```

## Setup

Install the package in an environment compatible with the original FastWAM stack:

```bash
pip install -e .
```

Place the Z-image checkpoint under:

```text
checkpoints/Z-Image/
  transformer/
  vae/
  tokenizer/
  text_encoder/
```

Prepare the LIBERO LeRobot-format data under:

```text
data/libero_mujoco3.3.2/
  libero_10_no_noops_lerobot/
  libero_goal_no_noops_lerobot/
  libero_object_no_noops_lerobot/
  libero_spatial_no_noops_lerobot/
```

For simulation evaluation, install the official LIBERO environment separately and make sure it is importable from the Python environment. This repository does not vendor the external environment source.

Use a repository-local LIBERO config directory when running evaluation:

```bash
export LIBERO_CONFIG_PATH="$(pwd)/.libero"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-fasteditwam}"
```

## Precompute Z-image Text Embeddings

Z-image training and evaluation use cached Qwen3 text embeddings:

```bash
python scripts/precompute_zimage_text_embeds.py \
  task=libero_zimage_action512_2cam224_1e-4
```

For the wider action expert:

```bash
python scripts/precompute_zimage_text_embeds.py \
  task=libero_zimage_action1024_2cam224_1e-4
```

The cache defaults to:

```text
data/text_embeds_cache/libero_zimage/
```

## Training

Single-node 8 GPU training:

```bash
bash scripts/train_zero1.sh 8 task=libero_zimage_action512_2cam224_1e-4
```

Alternative model width:

```bash
bash scripts/train_zero1.sh 8 task=libero_zimage_action1024_2cam224_1e-4
```

If you run a new dataset setup for the first time, set `pretrained_norm_stats` in `configs/data/libero_2cam.yaml` to `null` so the trainer can write `dataset_stats.json` in the run directory. Reuse that stats file for later runs.

## Evaluation

The LIBERO action-512 model weights are available on [Hugging Face](https://huggingface.co/wudongming/FastEditWAM/tree/main/runs/libero_zimage_action512_2cam224_1e-4/2026-06-21_06-42-54/checkpoints/weights).

Run one LIBERO task:

```bash
python experiments/libero/eval_libero_single.py \
  task=libero_zimage_action512_2cam224_1e-4 \
  ckpt=/path/to/checkpoint.pt \
  EVALUATION.dataset_stats_path=/path/to/dataset_stats.json \
  EVALUATION.task_suite_name=libero_spatial \
  EVALUATION.task_id=0
```

Run the manager over the configured LIBERO suites:

```bash
python experiments/libero/run_libero_manager.py \
  task=libero_zimage_action512_2cam224_1e-4 \
  ckpt=/path/to/checkpoint.pt \
  EVALUATION.dataset_stats_path=/path/to/dataset_stats.json
```

## Experiments

LIBERO reproduction results:

| Model | `libero_spatial` | `libero_object` | `libero_goal` | `libero_10` | Overall |
| --- | ---: | ---: | ---: | ---: | ---: |
| FastWAM | 97.20 | 99.60 | 97.60 | 92.80 | 96.80 |
| FastEditWAM (Z-image ) | 98.80 | 95.20 | 95.40 | 91.80 | 95.30 |

## Citation

If you find this project useful, please cite it as:

```bibtex
@software{wu2026fasteditwam,
  author = {Wu, Dongming},
  title = {FastEditWAM},
  year = {2026},
  url = {https://github.com/wudongming97/FastEditWAM}
}
```
