"""
Training entry for LMT-SSR (Lightweight Mixer-Transformer SSR).

Final manuscript configuration (SSR_options/train_recon2d_lmt_ssr.json):
  - Pre-modulation (Body1): Conv3
  - Modulation (PGM/PPM): enabled (net_G_para3 = True)
  - Post-modulation (Body2): RLFB -> Transformer (ET) -> BGM (MambaBlock) -> Conv3 (serial)
  - Feature width: C = 48 (266,916 parameters = 0.2669 M)
  - BGM settings: d_state=8, expand=1, mlp_ratio=1.5, scan_directions=2
  - Transformer heads: 8
"""

import argparse
import os
import sys

sys.path.append(os.getcwd())
sys.path.append(os.path.split(os.getcwd())[0])

from utils.option import AI_parse_read, AI_parse_process
from SSR_logic.main_train_plain import main


DEFAULT_DATASET_ROOT = r"E:\BioSR_Training_Data\CCPs_lsnr_DST"


def train_lmt_ssr(
    dataset_root=DEFAULT_DATASET_ROOT,
    target_iter=80000,
    net_tail="_lmt_ssr_c48",
    val_interval=5000,
    save_interval=5000,
    save_val_images=True,
    save_all_val_images=False,
    pretrained_netG=None,
):
    config_path = os.path.join(
        os.getcwd(), "SSR_options", "train_recon2d_lmt_ssr.json"
    )
    opt = AI_parse_read(config_path)

    opt["dataset_root"] = dataset_root
    opt["net_tail"] = net_tail
    opt["G_scheduler_IterNum"] = target_iter
    opt["num_iter_interval_val"] = val_interval
    opt["num_iter_interval_save"] = save_interval
    opt["save_val_images"] = save_val_images
    opt["save_all_val_images"] = save_all_val_images
    if pretrained_netG:
        opt["pretrained_netG"] = pretrained_netG

    opt = AI_parse_process(opt)
    main(opt)


def parse_args():
    parser = argparse.ArgumentParser(description="Train LMT-SSR (C=48 post-PGM serial).")
    parser.add_argument("--dataset-root", type=str, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--target-iter", type=int, default=80000)
    parser.add_argument("--net-tail", type=str, default="_lmt_ssr_c48")
    parser.add_argument("--val-interval", type=int, default=5000)
    parser.add_argument("--save-interval", type=int, default=5000)
    parser.add_argument("--pretrained-netG", type=str, default=None)
    parser.add_argument("--no-save-val-images", action="store_true")
    parser.add_argument("--save-all-val-images", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_lmt_ssr(
        dataset_root=args.dataset_root,
        target_iter=args.target_iter,
        net_tail=args.net_tail,
        val_interval=args.val_interval,
        save_interval=args.save_interval,
        save_val_images=not args.no_save_val_images,
        save_all_val_images=args.save_all_val_images,
        pretrained_netG=args.pretrained_netG,
    )
