"""
Training entry for LMT-SSR on the CCPs dataset.

LMT-SSR:
  - Body1: RLFB + Parallel ET-Mamba + Conv3
  - Body2: Conv3
  - C = 40
  - Mamba: d_state=8, expand=1, mlp_ratio=1.5, scan_directions=2
"""

import argparse
import os
import sys

sys.path.append(os.getcwd())
sys.path.append(os.path.split(os.getcwd())[0])

from utils.option import AI_parse_read, AI_parse_process
from SSR_logic.main_train_plain import main


DEFAULT_DATASET_ROOT = r"E:\BioSR_Training_Data\Microtubules_lsnr_DST"


def train_LMT(
    dataset_root=DEFAULT_DATASET_ROOT,
    target_iter=80000,
    net_tail="_MT_LMT-SSR",
    val_interval=5000,
    save_interval=5000,
    save_val_images=True,
    save_all_val_images=False,
):
    config_path = os.path.join(
        os.getcwd(), "SSR_options", "train_recon2d_phct_etmamba_parallel.json"
    )
    opt = AI_parse_read(config_path)

    opt["dataset_root"] = dataset_root
    opt["supervise"] = "self-supervised-val"
    opt["dataaug_random_angle_rotate"] = True
    opt["read_whole_dataset_toGPU"] = True
    opt["read_whole_dataset_toCPU"] = True

    opt["num_iter_interval_val"] = val_interval
    opt["num_iter_interval_save"] = save_interval
    # Save validation reconstructions by default so the generated image folder
    # contains actual outputs instead of only placeholder directories.
    opt["save_val_images"] = save_val_images
    opt["save_all_val_images"] = save_all_val_images

    opt["net_G_para1"] = "RLFB+ETMamba+Conv3"
    opt["net_G_para2"] = "Conv3"
    opt["net_G_para4"] = 40
    opt["net_G_para5"] = {
        "mamba_d_state": 8,
        "mamba_expand": 1,
        "mamba_mlp_ratio": 1.5,
        "mamba_scan_directions": 2,
    }

    opt["G_scheduler_IterNum"] = target_iter
    opt["net_tail"] = net_tail

    opt = AI_parse_process(opt)
    print("save_path =", opt["save_path"])
    print("Target iter =", opt["G_scheduler_IterNum"])
    print("net_G_para1 =", opt["net_G_para1"])
    print("net_G_para2 =", opt["net_G_para2"])
    print("net_G_para4 =", opt["net_G_para4"])
    print("Mamba cfg =", opt["net_G_para5"])
    print("val/save interval =", opt["num_iter_interval_val"], opt["num_iter_interval_save"])
    main(json_path=None, opt=opt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--target-iter", type=int, default=80000)
    parser.add_argument("--net-tail", type=str, default="_MT_LMT-SSR")
    parser.add_argument("--val-interval", type=int, default=5000)
    parser.add_argument("--save-interval", type=int, default=5000)
    args = parser.parse_args()

    train_LMT(
        dataset_root=args.dataset_root,
        target_iter=args.target_iter,
        net_tail=args.net_tail,
        val_interval=args.val_interval,
        save_interval=args.save_interval,
    )
