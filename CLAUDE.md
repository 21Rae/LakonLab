# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

LakonLab is the official PyTorch codebase for pi-H3, AsymFlow, pi-Flow, and GMFlow (diffusion / flow-matching research on large image, video and audio models). It is built on the MMCV 1.x config system and code structure (`mmcv==1.6.1`). Per-project docs with full training/eval instructions live in `docs/` (`piH3.md`, `AsymFlow.md`, `piFlow.md`, `GMFlow.md`) and in `configs/*/README.md`.

Target environment is Linux + CUDA, PyTorch 2.9+, Python 3.10. Most code paths need a GPU.

## Setup

```bash
uv pip install "setuptools<74"
uv pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -e . --no-build-isolation            # --no-build-isolation is required
uv pip install -e '.[sol]' --no-build-isolation     # optional Sol-Attn sparse attention
uv pip install -e '.[gmuon]' --no-build-isolation   # optional GMuon optimizer
```

CUDA extensions in `lakonlab/ops/{quant,gmflow_ops}` are optional and JIT-compile on first use; prebuild with `BUILD_EXT=quant,gmflow_ops` (quant also needs `CUTLASS_PATH`, otherwise Triton kernels are used). Breaking dependency bumps are recorded in `CHANGELOG.md`; `lakonlab/version.py` holds the version.

## Commands

There is no unit-test suite or lint config. "test" in this repo means running inference + evaluation from a config.

```bash
# Train / test (multi-GPU, the form used in all docs)
torchrun --nnodes=1 --nproc_per_node=8 tools/train.py <CONFIG> --launcher pytorch --diff_seed
torchrun --nnodes=1 --nproc_per_node=8 tools/test.py <CONFIG> --ckpt <CKPT> --launcher pytorch --diff_seed

# Convenience wrappers: single GPU runs tools/*.py directly, multiple GPUs spawn torch.distributed.launch
python train.py <CONFIG> --gpu-ids 0 1 2 3 [--work-dir DIR] [--resume-from CKPT] [--no-validate]
python test.py  <CONFIG> --ckpt <CKPT> --gpu-ids 0 [--data <splits>] [--skip-existing] [--reuse-viz]

# Quick sanity check on a tiny model
python train.py configs/gmflow/gmmlp_k64_checkerboard.py --gpu-ids 0
```

Other entry points: `tools/datasets/` (cache latents / prompt embeds before training, also run via torchrun), `tools/checkpoints/` (export to diffusers format, e.g. `export_piflow_to_diffusers.py`, `export_asymflow_to_diffusers.py`), `tools/fitting/` (AsymFlow subspace fitting), `demo/` (standalone diffusers-pipeline examples, Gradio apps, toy training scripts). Outputs go to `work_dirs/<name>` (gitignored).

## Architecture

**Config-driven registry construction.** Everything is built from MMCV-style Python configs (`configs/<project>/*.py`) through registries: `MODELS` / `MODULES` in `lakonlab/models/builder.py`, plus dataset, evaluation-metric, hook and optimizer registries in their respective packages. A config's `type=` string must match a registered class name, so new classes must be decorated with the registry and imported from the package `__init__.py`. Configs compose through `_base_` lists. Files starting with `_` (e.g. `_ddp_train.py`, `_fsdp_train.py`, `_data_trainval.py`, `_text_encoder.py`) are shared fragments. Switching DDP↔FSDP is done by swapping the `_base_` entry. Naming convention: `*_Ngpus.py` = training config, `*_test.py` = inference/eval config.

**Three-level model nesting** (see any config's `model = dict(...)`):
1. **Top-level model** (`lakonlab/models/*.py`, `MODELS`): `Diffusion2D`, `LatentDiffusionClassImage`, `LatentDiffusionTextImage`, `LatentDiffusionTextImageAudio`. Each wraps VAE / text encoder and handles data → latents, train step, and test step. Base classes are in `base.py` → `base_diffusion.py`. The `*SD` variants (`base_diffusion_sd.py`) add a trainable `critic` network alongside teacher/student. Holds `diffusion`, optional `diffusion_ema`, and `teacher`, with weight tying between them for LoRA/distillation.
2. **Diffusion/flow algorithm** (`lakonlab/models/diffusions/`): `GaussianFlow` (FM baseline), `GMFlow`, `MultiGaussianFlow`, `AsymFlow`, `PiFlowImitation` (pi-Flow distillation, with policies in `piflow_policies/`: `GMFlow`, `DX`). Samplers and the flow ODE/SDE schedulers (`FlowSDEScheduler`, `FlowMapSDEScheduler`, ...) live in `schedulers/`.
3. **Denoising network** (`lakonlab/models/architectures/`): wrappers around diffusers transformers (`diffusers/`: FLUX, FLUX.2, Qwen, Wan, MiniMax H3, SD3, ...) and project-specific heads (`gmflow/` GM output heads, `dxflow/`, `asymflow/`, `lightningdit/`, `sol_h3/`). `pretrained=` / `pretrained_adapter=` accept local paths, S3, `huggingface://<repo>/<path>`, or HTTP URLs.

`train_cfg` / `test_cfg` in the config are passed down into these modules (e.g. `nfe`, guidance scales, `grad_accum_batch_size`).

**Training infrastructure.** `lakonlab/apis/train.py` + `lakonlab/runner/` (`DynamicIterBasedRunner`, hooks for EMA / checkpoint / LR / logging (text, wandb), custom optimizers including `gmuon_adamw`, `stiefel_adamw`). `lakonlab/parallel/` implements DDP / FSDP / FSDP2 (`module_wrapper`, `fsdp_kwargs` with `tie_key_mappings` in configs). Model-level performance options in configs: `compile_forward` / `bucket_warmup` (torch.compile), `attention_backend_config`, `freeze_quant_config` (W8A8 quantization of frozen linears via `lakonlab/ops/quant`).

**Evaluation.** `lakonlab/evaluation/` holds the eval hooks and metrics (FID/KID/IS/PR via `InceptionMetrics`, CLIP, VQAScore, HPSv2/v3, warping error, ...). Configs define an `evaluation` list of dicts with metrics per data split. Custom metrics receive images in [0, 1]. Results include HTML visualizations (`lakonlab/ui/media_viewer`).

**Inference pipelines.** `lakonlab/pipelines/` contains diffusers-compatible pipelines (`PiFluxPipeline`, `PiQwenPipeline`, `PiFlux2Pipeline`, MiniMax H3, GMDiT, ...) with `load_lakonlab_adapter(...)` for loading released adapters from HuggingFace. These are independent of the config/runner stack and are used by `demo/` and ComfyUI.

**Ops.** `lakonlab/ops/`: attention backends, LoRA, quantization, GMFlow CUDA kernels, and `sol_attn/` (vendored NVIDIA Sol-Engine sparse attention for sm100/sm120; see its `UPSTREAM.md` / `THIRD_PARTY_NOTICES.md` before modifying).

## Data

`data/` is gitignored except prompt lists (GenEval, DPG-Bench, VBench, LongText) and ImageNet labels. Datasets and checkpoints are expected under `data/` and `checkpoints/`, or on S3 / HuggingFace as referenced by configs.
