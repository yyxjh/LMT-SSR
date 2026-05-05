# LMT-SSR

## Project Overview

LMT-SSR is a deep learning project for 2D structured illumination microscopy (SIM) super-resolution reconstruction. It is based on the PHCT / SSR-SIM reconstruction framework and introduces a lightweight Parallel ET-Mamba module for self-supervised reconstruction of low-SNR SIM data.

The repository mainly contains:

- `train_LMT-SSR.py`: training entry for LMT-SSR.
- `SSR_model/`: network architectures, losses, and model wrappers.
- `SSR_data/`: dataset loading and training augmentation.
- `SSR_logic/`: training loop.
- `SSR_options/`: training configuration files.
- `SIR_options/`: SIM reconstruction and OTF configuration files.
- `trained_model/`: pretrained LMT-SSR checkpoint.
- `utils/`: utilities for MRC I/O, image processing, and option parsing.

The default training configuration uses:

- `net_G_para1 = RLFB+ETMamba+Conv3`
- `net_G_para2 = Conv3`
- `net_G_para4 = 40`
- `mamba_d_state = 8`
- `mamba_expand = 1`
- `mamba_mlp_ratio = 1.5`
- `mamba_scan_directions = 2`

## Environment Setup

Create a dedicated Conda environment:

```bash
conda create -n lmt-ssr python=3.10 -y
conda activate lmt-ssr
```

Install PyTorch according to your CUDA version. For CUDA 12.4:

```bash
pip install torch==2.5.1+cu124 torchvision==0.20.1+cu124 --extra-index-url https://download.pytorch.org/whl/cu124
```

Install the remaining dependencies:

```bash
pip install -r requirements.txt
```

Note: some scripts import `SIR_core`, the SIM reconstruction backend used by SSR-SIM. If `SIR_core` is missing at runtime, place the compatible `SIR_core` folder in the project root or add it to `PYTHONPATH`.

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
python train_LMT-SSR.py \
  --dataset-root /path/to/processed_dataset \
  --target-iter 80000 \
  --val-interval 5000 \
  --save-interval 5000
```

Training outputs are saved under the dataset directory, for example:

```text
self-supervised-val_reconstruction_phct_MT_LMT-SSR/
```

A pretrained checkpoint is provided at:

```text
trained_model/PSNR_BEST_G.pth
```

To continue training from this checkpoint, set `pretrained_netG` in the training JSON configuration to this path before running the training command.
