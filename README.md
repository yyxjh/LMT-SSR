# LMT-SSR

LMT-SSR is a research codebase for self-supervised 2D structured illumination microscopy (SIM) reconstruction. The current model builds on the PHCT/SSR-SIM reconstruction pipeline and adds a lightweight parallel ET-Mamba feature mixer for low-SNR SIM super-resolution reconstruction.

## Highlights

- Self-supervised validation training for 2D SIM reconstruction.
- PHCT-style reconstruction network with configurable RLFB, efficient transformer, convolution, and Mamba-like blocks.
- Parallel ET-Mamba block implemented in pure PyTorch, without extra custom CUDA kernels.
- Training and validation utilities for BioSR-style `.npy` datasets with SIM/raw pairs, illumination parameters, and per-sample JSON metadata.
- Validation metric export to CSV and summary text.

## Repository Structure

```text
.
├── train_LMT-SSR.py                         # Main LMT-SSR training entry
├── val_metrics.py                           # Evaluate a checkpoint on validation data
├── SSR_options/                             # Training JSON configs
├── SIR_options/                             # SIM reconstruction / OTF configs
├── SSR_model/                               # Network, loss, and model wrappers
├── SSR_data/                                # Dataset loaders and augmentation
├── SSR_logic/                               # Training loop
├── SSR_dst/                                 # Data conversion helpers
├── OTFs/                                    # Example OTF files
├── Demo/                                    # Dataset preparation / reconstruction helpers
├── utils/                                   # MRC, image, option, and tool utilities
└── requirements.txt
```

## Environment

Tested environments noted by the original project:

- Python 3.10.10 with PyTorch 2.5.1
- Python 3.8.10 with PyTorch 1.13.1

Create an environment:

```bash
conda create -n lmt-ssr python=3.10 -y
conda activate lmt-ssr
```

Install PyTorch for your CUDA version from the official PyTorch instructions first. For CUDA 12.4, for example:

```bash
pip install torch==2.5.1+cu124 torchvision==0.20.1+cu124 --extra-index-url https://download.pytorch.org/whl/cu124
```

Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

Note: some scripts import `SIR_core`, the compiled SIM reconstruction backend used by SSR-SIM. This repository does not currently include that folder. Add the compatible `SIR_core` package to the project root or to `PYTHONPATH` before running code paths that call conventional SIM reconstruction.

## Dataset Layout

Training expects a processed dataset root with folders such as:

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

Each image folder contains numbered `.npy` patches. `train_Para` and `val_Para` contain illumination parameter `.npy` files, and `train_Json` / `val_Json` contain the corresponding SIM metadata JSON files.

`Demo/DEMO.py` contains helper functions for generating noisy BioSR-style data and converting it into this training layout. Those helpers require the external `SIR_core` backend.

## Training

Run the default LMT-SSR training configuration:

```bash
python train_LMT-SSR.py \
  --dataset-root /path/to/processed_dataset \
  --target-iter 80000 \
  --val-interval 5000 \
  --save-interval 5000
```

The default model configuration uses:

- `net_G_para1 = RLFB+ETMamba+Conv3`
- `net_G_para2 = Conv3`
- `net_G_para4 = 40`
- `mamba_d_state = 8`
- `mamba_expand = 1`
- `mamba_mlp_ratio = 1.5`
- `mamba_scan_directions = 2`

Outputs are saved under the dataset root in a folder named like:

```text
self-supervised-val_reconstruction_phct_MT_LMT-SSR/
```

That output folder contains checkpoints, validation images, logs, plots, and metric arrays.

## Validation

Evaluate a saved checkpoint:

```bash
python val_metrics.py \
  --checkpoint /path/to/checkpoint.pth \
  --dataset-root /path/to/processed_dataset \
  --config SSR_options/train_recon2d_phct_etmamba_parallel.json
```

The script writes `val_metrics.csv`, `val_summary.txt`, and `val_log.txt` to the requested output directory or to a timestamped folder under the dataset root.

## Configuration

Main training configs:

- `SSR_options/train_recon2d_phct_etmamba_parallel.json`: default LMT-SSR / parallel ET-Mamba config.
- `SSR_options/train_recon2d_phct.json`: baseline PHCT-style config.

SIR / OTF configs:

- `SIR_options/biosr_tirf_488.json`
- `SIR_options/biosr_lownagi_488.json`
- `SIR_options/MultiSIM002_tirf_488.json`

If `.mrc` or OTF files cannot be found, check the relative paths in the JSON files. Paths may need to be adjusted depending on whether the project is run from an IDE, terminal, Windows, or Linux.

## GitHub Upload

After creating an empty GitHub repository, connect and push:

```bash
git init
git add .
git commit -m "Initial commit"
git branch -M main
git remote add origin https://github.com/<USER>/<REPO>.git
git push -u origin main
```

If you use SSH instead of HTTPS:

```bash
git remote add origin git@github.com:<USER>/<REPO>.git
git push -u origin main
```

## Citation

If this code is used as part of work derived from SSR-SIM, please cite the original SSR-SIM paper:

```bibtex
@article{liu2025ssrsim,
  title = {Bio-friendly and high-precision super-resolution imaging through self-supervised reconstruction structured illumination microscopy},
  author = {Liu, Jiahao and Dong, Xue and Lu, Huaide and Liu, Tao and Liu, Wei and Hu, Xinyao and Meng, Quan and Jiang, Amin and Jiang, Tao and Geng, Xiaohan and Liu, Haosen and Cheng, Jun and Lam, Edmund Y. and Liu, Yan-Jun and Tan, Shan and Li, Dong},
  journal = {Nature Methods},
  year = {2025}
}
```

## License

No license file is currently included. Add a `LICENSE` file before public release if you want others to have explicit permission to use, modify, or redistribute the code.
