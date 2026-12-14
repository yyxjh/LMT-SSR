# LMT-SSR

## Project Overview

LMT-SSR (Lightweight Mixer–Transformer SSR) is a compact physics-guided self-supervised 2D structured illumination microscopy (SIM) reconstruction network built within the PHCT / SSR-SIM framework.

> **Version Update**: The earlier `C = 40` pre-modulation parallel checkpoint (`trained_model/PSNR_BEST_G.pth`) and configuration (`SSR_options/train_recon2d_phct_etmamba_parallel.json`) have been removed and replaced by the latest `C = 48` post-modulation serial version (`SSR_options/train_recon2d_lmt_ssr.json` and `trained_model/LMT_SSR_CCPs_C48_80k.pth`).

The repository mainly contains:

- `train_LMT-SSR.py`: training entry for LMT-SSR.
- `SSR_model/`: network architectures, losses, and model wrappers.
- `SSR_data/`: dataset loading and training augmentation.
- `SSR_logic/`: training loop.
- `SSR_options/`: training configuration files (`train_recon2d_lmt_ssr.json` for LMT-SSR, `train_recon2d_phct.json` for SSR-SIM).
- `SIR_options/`: SIM reconstruction and OTF configuration files.
- `trained_model/`: pretrained LMT-SSR CCPs checkpoint (`LMT_SSR_CCPs_C48_80k.pth`).
- `utils/`: utilities for MRC I/O, image processing, and option parsing.

The default LMT-SSR configuration (`SSR_options/train_recon2d_lmt_ssr.json`) uses:

- `net_G_para1 = "Conv3"` (pre-modulation encoding)
- `net_G_para3 = true` (physics-guided modulation, PGM / PPM)
- `net_G_para2 = "RLFB+ET+Mamba+Conv3"` (serial post-modulation refinement: RLFB → Transformer → BGM → Conv3)
- `net_G_para4 = 48` (`266,916` parameters)
- `transformer_num_heads = 8`
- `mamba_d_state = 8`, `mamba_expand = 1`, `mamba_mlp_ratio = 1.5`, `mamba_scan_directions = 2`

Note: The sequence refinement block is termed **Bidirectional Gated Mixer (BGM)** in the manuscript (implemented in pure PyTorch without recurrent selective state-space scans); the legacy identifier `Mamba` / `MambaBlock` (`SSR_model/mamba_modules.py`) is retained in configuration keys and class names for compatibility.

## Environment Setup

Create a dedicated Conda environment:

```bash
conda create -n lmt-ssr python=3.10 -y
conda activate lmt-ssr
```

Install PyTorch matching your CUDA version, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

Note: Some scripts import `SIR_core`, the SIM reconstruction backend used by SSR-SIM. If `SIR_core` is missing at runtime, place the compatible `SIR_core` folder in the project root or add it to `PYTHONPATH`.

## Training

Before training, prepare a processed dataset directory with the following structure:

```text
DATASET_ROOT/
├── train_Raw_LSNR_1/
├── train_Raw_LSNR_2/
├── train_SIM_LSNR_1/
├── train_SIM_LSNR_2/
├── train_Raw_HSNR/
├── train_SIM_HSNR/
├── train_Para/
├── train_Json/
├── val_Raw_LSNR_1/
├── val_SIM_LSNR_1/
├── val_Raw_HSNR/
├── val_SIM_HSNR/
├── val_Para/
└── val_Json/
```

Run the default LMT-SSR training:

```bash
python train_LMT-SSR.py   --dataset-root /path/to/processed_dataset   --target-iter 80000   --val-interval 5000   --save-interval 5000
```

A pretrained BioSR CCPs checkpoint for the latest `C = 48` architecture is provided at:

```text
trained_model/LMT_SSR_CCPs_C48_80k.pth
```

To continue training or fine-tune from this checkpoint, pass `--pretrained-netG trained_model/LMT_SSR_CCPs_C48_80k.pth` (or set `pretrained_netG` in `SSR_options/train_recon2d_lmt_ssr.json`).
