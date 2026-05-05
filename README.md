# LMT-SSR

## 项目介绍

LMT-SSR 是一个用于 2D 结构光照明显微成像（Structured Illumination Microscopy, SIM）超分辨重建的深度学习项目。该项目基于 PHCT / SSR-SIM 重建框架，引入轻量化的 Parallel ET-Mamba 模块，用于低信噪比 SIM 数据的自监督超分辨重建。

项目主要包含：

- `train_LMT-SSR.py`：LMT-SSR 训练入口。
- `SSR_model/`：网络结构、损失函数和模型封装。
- `SSR_data/`：数据读取与训练增强。
- `SSR_logic/`：训练流程。
- `SSR_options/`：训练配置文件。
- `SIR_options/`：SIM 重建与 OTF 相关配置。
- `utils/`：MRC 读写、图像处理、配置解析等工具函数。

默认训练配置使用：

- `net_G_para1 = RLFB+ETMamba+Conv3`
- `net_G_para2 = Conv3`
- `net_G_para4 = 40`
- `mamba_d_state = 8`
- `mamba_expand = 1`
- `mamba_mlp_ratio = 1.5`
- `mamba_scan_directions = 2`

## 环境安装

建议使用 Conda 创建独立 Python 环境：

```bash
conda create -n lmt-ssr python=3.10 -y
conda activate lmt-ssr
```

根据自己的 CUDA 版本安装 PyTorch。以 CUDA 12.4 为例：

```bash
pip install torch==2.5.1+cu124 torchvision==0.20.1+cu124 --extra-index-url https://download.pytorch.org/whl/cu124
```

然后安装其余依赖：

```bash
pip install -r requirements.txt
```

注意：部分脚本会导入 `SIR_core`，这是 SSR-SIM 使用的 SIM 重建后端。如果运行时提示找不到 `SIR_core`，需要将对应版本的 `SIR_core` 文件夹放到项目根目录，或加入 `PYTHONPATH`。

## 训练

训练前需要准备好处理后的数据集目录，目录中应包含如下文件夹：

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

运行默认 LMT-SSR 训练：

```bash
python train_LMT-SSR.py \
  --dataset-root /path/to/processed_dataset \
  --target-iter 80000 \
  --val-interval 5000 \
  --save-interval 5000
```

训练结果会保存在数据集目录下，例如：

```text
self-supervised-val_reconstruction_phct_MT_LMT-SSR/
```
