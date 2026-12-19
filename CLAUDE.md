# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Uni3R is a CVPR 2026 research project for **Unified 3D Reconstruction and Semantic Understanding via Generalizable Gaussian Splatting from Unposed Multi-View Images**. It reconstructs 3D scenes from multi-view images (2, 8, or 16 views) using Gaussian Splatting, combining geometric reconstruction with semantic understanding.

## Environment Setup

```bash
conda create -n uni3r python=3.10
conda activate uni3r
conda install pytorch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 pytorch-cuda=12.1 -c pytorch -c nvidia -y
conda install pytorch-cluster pytorch-scatter pytorch-sparse -c pyg -y
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
pip install submodules/diff-gaussian-rasterization
pip install git+https://github.com/openai/CLIP.git
pip install git+https://github.com/facebookresearch/pytorch3d.git
pip install git+https://github.com/nerfstudio-project/gsplat.git

# Build croco model
cd submodules/dust3r/croco/models/curope && python setup.py build_ext --inplace && cd ../../../../..
```

Pretrained weights required in `checkpoints/pretrained_models/`:
- `demo_e200.ckpt` — LSeg model (download via `gdown 1FTuHY1xPUkM-5gaDtMfgCl3D0gR89WV7`)
- Uni3R checkpoints from [HuggingFace](https://huggingface.co/HorizonRobotics/Uni3R)

## Common Commands

**Training** (multi-GPU via torchrun, 8 GPUs by default):
```bash
bash scripts/train.sh        # 2-view training
bash scripts/train_8views.sh # 8-view training
bash scripts/train_16views.sh # 16-view training
```

**Testing/Evaluation**:
```bash
bash scripts/test.sh         # 2-view evaluation on ScanNet
bash scripts/test_8views.sh  # 8-view evaluation
bash scripts/test_16views.sh # 16-view evaluation
```

Results are saved to `checkpoints/output/` by default.

## Architecture

The codebase builds on DUSt3R and VGGT as foundational models, patching them at import time in `train.py` and `test.py`:

- **`train.py`** / **`test.py`**: Entry points that monkey-patch `dust3r.inference.loss_of_one_batch`, `dust3r.losses.Regr3D`, `dust3r.losses.GaussianLoss`, and `dust3r.datasets` with Uni3R-specific implementations, then delegate to DUSt3R's training/testing infrastructure.
- **`uni3r/uni3r.py`**: Core `Uni3R(nn.Module)` class. Loads VGGT-1B as a frozen "distiller", creates a trainable `VGGT_IntrEmb` variant with intrinsic embeddings, adds a DPT head for dense features, a Gaussian attribute projection head, LSeg feature extractor for semantic features, and a `GaussianHead` for rendering.
- **`uni3r/configs.py`**: Typed configuration dataclasses (`LSMConfig`, `GaussianHeadConfig`, etc.). Default values in `configs/default.yaml`.
- **`uni3r/gaussian_head.py`**: Gaussian splatting head that produces Gaussian parameters and renders via custom CUDA rasterization.
- **`uni3r/loss.py`**: Custom losses — `GaussianLoss` (training), `TestLoss` (evaluation with pose alignment), `DepthMetrics`.
- **`uni3r/lseg.py`**: LSeg feature extractor wrapper for semantic guidance.
- **`uni3r/dpt_head.py`**: DPT (Dense Prediction Transformer) head for dense feature extraction.
- **`uni3r/vggt_w_intr_emb.py`**: VGGT variant with intrinsic camera embedding injection.
- **`uni3r/ptv3.py`**: Point Transformer V3 integration for point cloud processing.
- **`uni3r/utils/`**: Camera utilities, CUDA splatting, Gaussian model management, weight conversion, Umeyama alignment, visualization.

**Datasets** (`uni3r/datasets/`):
- `scannet.py` / `scannetpp.py`: Training datasets (ScanNet and ScanNet++)
- `testdata.py`: Test dataset loader

**Submodules** (`submodules/`):
- `dust3r/`: DUSt3R base model (3D reconstruction from image pairs)
- `vggt/`: VGGT (Visual Geometry Guided Transformer)
- `diff-gaussian-rasterization/`: Custom C++/CUDA Gaussian rasterization kernels
- `lang_seg/`: LSeg (Language-Driven Semantic Segmentation)

## Key Configuration

All model hyperparameters are in `configs/default.yaml` and loaded via omegaconf. Key sections:
- `dust3r_config`: DUSt3R backbone settings (freeze mode, pretrained path)
- `point_transformer_config`: Point Transformer V3 architecture (depths, channels, heads)
- `gaussian_head_config`: Gaussian rendering settings (residual flags, feature dimensions)
- `lseg_config`: LSeg pretrained path and resolution settings

## Data Preparation

ScanNet and ScanNet++ datasets require signed agreements. See `data_process/data.md` for preprocessing instructions.
