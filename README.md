# LMT-SSR

## Project Overview

LMT-SSR (Lightweight Mixer–Transformer SSR) is a compact physics-guided self-supervised 2D structured illumination microscopy (SIM) reconstruction network built within the PHCT / SSR-SIM framework.

The repository contains:

- `SSR_model/`: network architectures, losses, and model wrappers.
- `SSR_options/`: network configuration files (`train_recon2d_lmt_ssr.json` for LMT-SSR, `train_recon2d_phct.json` for SSR-SIM).
- `trained_model/`: pretrained LMT-SSR BioSR CCPs checkpoint (`LMT_SSR_CCPs_C48_80k.pth`).
- `SSR_dst/`: parameter processing and raw-data weighting helpers.
- `OTFs/`: 2D OTF files.
- `utils/`: utilities for MRC I/O, image processing, and option parsing.
- `val_metrics.py`: validation metric computation (PSNR, SSIM, MS-SSIM, NRMSE).

## Model Configuration

The LMT-SSR configuration (`SSR_options/train_recon2d_lmt_ssr.json`) uses:

- `net_G_para1 = "Conv3"` (pre-modulation encoding)
- `net_G_para3 = true` (physics-guided modulation, PGM / PPM)
- `net_G_para2 = "RLFB+ET+Mamba+Conv3"` (serial post-modulation refinement: RLFB → Transformer → BGM → Conv3)
- `net_G_para4 = 48` (`266,916` parameters)
- `transformer_num_heads = 8`
- `mamba_d_state = 8`, `mamba_expand = 1`, `mamba_mlp_ratio = 1.5`, `mamba_scan_directions = 2`

Note: The sequence refinement block is termed **Bidirectional Gated Mixer (BGM)** in the manuscript (implemented in pure PyTorch without recurrent selective state-space scans); the legacy identifier `Mamba` / `MambaBlock` (`SSR_model/mamba_modules.py`) is retained in configuration keys and class names for compatibility.

## Pretrained Checkpoint

A pretrained BioSR CCPs checkpoint for LMT-SSR (`C = 48`, 80,000 iterations) is provided at:

```text
trained_model/LMT_SSR_CCPs_C48_80k.pth
```
