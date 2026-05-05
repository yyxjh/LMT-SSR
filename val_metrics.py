import argparse
import csv
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.append(os.getcwd())
sys.path.append(os.path.split(os.getcwd())[0])

from SSR_data.select_dataset import define_Dataset
from SSR_model.select_model import define_Model
from utils.image_process import calculate_index
from utils.option import AI_parse_read
from utils.tools import WriteOutputTxt, get_timestamp, mkdir


def build_eval_opt(
    config_path,
    dataset_root,
    checkpoint_path,
    supervise=None,
    output_dir=None,
    net_g_para1=None,
    net_g_para2=None,
    net_g_para4=None,
    mamba_d_state=None,
    mamba_expand=None,
    mamba_mlp_ratio=None,
    mamba_scan_directions=None,
):
    opt = AI_parse_read(config_path)

    opt["dataset_root"] = dataset_root
    opt["pretrained_netG"] = checkpoint_path
    if supervise is not None:
        opt["supervise"] = supervise
    if net_g_para1 is not None:
        opt["net_G_para1"] = net_g_para1
    if net_g_para2 is not None:
        opt["net_G_para2"] = net_g_para2
    if net_g_para4 is not None:
        opt["net_G_para4"] = net_g_para4
    if any(v is not None for v in [mamba_d_state, mamba_expand, mamba_mlp_ratio, mamba_scan_directions]):
        if opt.get("net_G_para5") is None:
            opt["net_G_para5"] = {}
        if mamba_d_state is not None:
            opt["net_G_para5"]["mamba_d_state"] = mamba_d_state
        if mamba_expand is not None:
            opt["net_G_para5"]["mamba_expand"] = mamba_expand
        if mamba_mlp_ratio is not None:
            opt["net_G_para5"]["mamba_mlp_ratio"] = mamba_mlp_ratio
        if mamba_scan_directions is not None:
            opt["net_G_para5"]["mamba_scan_directions"] = mamba_scan_directions

    assert opt["supervise"] in [
        "full-supervised",
        "full-supervised-val",
        "self-supervised",
        "self-supervised-val",
    ]
    if opt["supervise"] == "full-supervised-val":
        opt["supervise"] = "full-supervised"

    assert opt["data"] in ["2d-sim", "3d-sim"]
    assert opt["model"] in ["reconstruction"]

    opt["is_train"] = False
    opt["dataset_root"] = os.path.expanduser(opt["dataset_root"])
    opt["pretrained_netG"] = os.path.expanduser(opt["pretrained_netG"])
    opt["val_need_gt"] = opt["supervise"] in ["full-supervised", "self-supervised-val", "onetps-self-supervised-val"]
    opt["need_para"] = True

    opt["dataset_path"] = {
        "train_RAW_LSNR_1": os.path.join(opt["dataset_root"], "train_Raw_LSNR_1"),
        "train_RAW_LSNR_2": os.path.join(opt["dataset_root"], "train_Raw_LSNR_2"),
        "train_RAW_HSNR": os.path.join(opt["dataset_root"], "train_Raw_HSNR"),
        "train_SIM_LSNR_1": os.path.join(opt["dataset_root"], "train_SIM_LSNR_1"),
        "train_SIM_LSNR_2": os.path.join(opt["dataset_root"], "train_SIM_LSNR_2"),
        "train_SIM_HSNR": os.path.join(opt["dataset_root"], "train_SIM_HSNR"),
        "train_WF_LSNR_1": os.path.join(opt["dataset_root"], "train_WF_LSNR_1"),
        "train_WF_LSNR_2": os.path.join(opt["dataset_root"], "train_WF_LSNR_2"),
        "train_WF_HSNR": os.path.join(opt["dataset_root"], "train_WF_HSNR"),
        "train_PreDeModPattern": os.path.join(opt["dataset_root"], "train_PreDeModPattern"),
        "train_PreDeModPatternPSF": os.path.join(opt["dataset_root"], "train_PreDeModPatternPSF"),
        "val_RAW_LSNR_1": os.path.join(opt["dataset_root"], "val_Raw_LSNR_1"),
        "val_RAW_LSNR_2": os.path.join(opt["dataset_root"], "val_Raw_LSNR_2"),
        "val_RAW_HSNR": os.path.join(opt["dataset_root"], "val_Raw_HSNR"),
        "val_SIM_LSNR_1": os.path.join(opt["dataset_root"], "val_SIM_LSNR_1"),
        "val_SIM_LSNR_2": os.path.join(opt["dataset_root"], "val_SIM_LSNR_2"),
        "val_SIM_HSNR": os.path.join(opt["dataset_root"], "val_SIM_HSNR"),
        "val_WF_LSNR_1": os.path.join(opt["dataset_root"], "val_WF_LSNR_1"),
        "val_WF_LSNR_2": os.path.join(opt["dataset_root"], "val_WF_LSNR_2"),
        "val_WF_HSNR": os.path.join(opt["dataset_root"], "val_WF_HSNR"),
        "val_PreDeModPattern": os.path.join(opt["dataset_root"], "val_PreDeModPattern"),
        "val_PreDeModPatternPSF": os.path.join(opt["dataset_root"], "val_PreDeModPatternPSF"),
    }
    opt["para_path"] = {
        "train_PARA": os.path.join(opt["dataset_root"], "train_Para"),
        "val_PARA": os.path.join(opt["dataset_root"], "val_Para"),
    }
    opt["json_path"] = {
        "train_JSON": os.path.join(opt["dataset_root"], "train_Json"),
        "val_JSON": os.path.join(opt["dataset_root"], "val_Json"),
    }

    dataset_use = {
        "train_RAW_LSNR_1": False,
        "train_RAW_LSNR_1_pattern": False,
        "train_RAW_LSNR_2": False,
        "train_RAW_HSNR": False,
        "train_SIM_LSNR_1": False,
        "train_SIM_LSNR_2": False,
        "train_SIM_HSNR": False,
        "train_WF_LSNR_1": False,
        "train_WF_LSNR_2": False,
        "train_WF_HSNR": False,
        "train_PreDeModPattern": False,
        "train_PreDeModPatternPSF": False,
        "val_RAW_LSNR_1": False,
        "val_RAW_LSNR_2": False,
        "val_RAW_HSNR": False,
        "val_SIM_LSNR_1": False,
        "val_SIM_LSNR_2": False,
        "val_SIM_HSNR": False,
        "val_WF_LSNR_1": False,
        "val_WF_LSNR_2": False,
        "val_WF_HSNR": False,
        "val_PreDeModPattern": False,
        "val_PreDeModPatternPSF": False,
    }

    opt["raw_scale"] = 1
    if opt["data"] == "2d-sim":
        opt["sim_scale"] = 2
        opt["raw_shape_OPC"] = (3, 3, 1)
        opt["sim_shape_OPC"] = (1, 1, 1)
        opt["wf_shape_OPC"] = None
    elif opt["data"] == "3d-sim":
        opt["sim_scale"] = 2
        opt["raw_shape_OPC"] = (3, 5, 1)
        opt["sim_shape_OPC"] = (1, 1, 1)
        opt["wf_shape_OPC"] = None
    else:
        raise NotImplementedError

    opt["net_scale"] = opt["sim_scale"] // opt["raw_scale"]
    opt["net_channel_in"] = opt["raw_shape_OPC"][0] * opt["raw_shape_OPC"][1]
    opt["net_channel_out"] = opt["sim_shape_OPC"][0] * opt["sim_shape_OPC"][1]

    if opt["supervise"] == "full-supervised":
        dataset_use["val_RAW_LSNR_1"] = True
        dataset_use["val_SIM_HSNR"] = True
    elif opt["supervise"] == "self-supervised-val":
        dataset_use["val_RAW_LSNR_1"] = True
        dataset_use["val_SIM_HSNR"] = True
    elif opt["supervise"] == "self-supervised":
        dataset_use["val_RAW_LSNR_1"] = True
    else:
        raise NotImplementedError(f"Unsupported supervise mode for val script: {opt['supervise']}")

    opt["dataset_use"] = dataset_use
    opt["read_whole_dataset_toGPU"] = False
    opt["read_whole_dataset_toCPU"] = False
    opt["dataloader_num_workers"] = 0

    if output_dir is None:
        ckpt_name = os.path.splitext(os.path.basename(checkpoint_path))[0]
        output_dir = os.path.join(opt["dataset_root"], f"val_metrics_{ckpt_name}_{get_timestamp()}")
    opt["save_path"] = output_dir
    mkdir(opt["save_path"])

    return opt


def evaluate(opt, metric_border):
    assert torch.cuda.is_available(), "This project hardcodes CUDA in several modules, so evaluation requires a CUDA environment."
    assert opt["val_need_gt"], "Current supervise setting does not provide validation GT, so PSNR/SSIM cannot be computed."
    assert os.path.exists(opt["pretrained_netG"]), f"Checkpoint not found: {opt['pretrained_netG']}"

    log_path = os.path.join(opt["save_path"], "val_log.txt")
    outinfo = WriteOutputTxt(log_path)
    opt["outinfo"] = outinfo

    outinfo.info(f"config_path: {opt['opt_path']}\n")
    outinfo.info(f"dataset_root: {opt['dataset_root']}\n")
    outinfo.info(f"checkpoint: {opt['pretrained_netG']}\n")
    outinfo.info(f"supervise: {opt['supervise']}\n")
    outinfo.info(f"metric_border: {metric_border}\n")

    val_set = define_Dataset(opt, "val")
    val_loader = DataLoader(val_set, batch_size=1, shuffle=False, num_workers=0, drop_last=False, pin_memory=False)
    outinfo.info(f"val_size: {len(val_set)}\n")

    model = define_Model(opt)
    model.load()
    model.netG.eval()

    rows = []
    for idx, batch in enumerate(val_loader, start=1):
        image_name = os.path.basename(batch["input_path"][0])

        model.feed_data_val(batch)
        model.val()
        visuals = model.current_visuals(need_input=False, need_target=True)

        nrmse, psnr, ssim, msssim = calculate_index(
            visuals["sim_target_data"],
            visuals["sim_infer_data"],
            border=metric_border,
        )

        row = {
            "index": idx,
            "image": image_name,
            "nrmse": float(nrmse),
            "psnr": float(psnr),
            "ssim": float(ssim),
            "msssim": float(msssim),
        }
        rows.append(row)
        outinfo.info(
            "SIM -> {:>10s} | psnr:{:<5.2f}dB | nrmse:{:<5.4f} | ssim:{:<5.4f} | msssim:{:<5.4f}\n".format(
                image_name, row["psnr"], row["nrmse"], row["ssim"], row["msssim"]
            )
        )

    summary = {
        "count": len(rows),
        "avg_psnr": float(np.mean([row["psnr"] for row in rows])),
        "avg_ssim": float(np.mean([row["ssim"] for row in rows])),
        "avg_msssim": float(np.mean([row["msssim"] for row in rows])),
        "avg_nrmse": float(np.mean([row["nrmse"] for row in rows])),
    }

    outinfo.info(
        "SIM --> avg_psnr:{:<5.2f}dB, avg_nrmse:{:<5.4f}, avg_ssim:{:<5.4f}, avg_msssim:{:<5.4f}\n".format(
            summary["avg_psnr"],
            summary["avg_nrmse"],
            summary["avg_ssim"],
            summary["avg_msssim"],
        )
    )

    csv_path = os.path.join(opt["save_path"], "val_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "image", "nrmse", "psnr", "ssim", "msssim"])
        writer.writeheader()
        writer.writerows(rows)

    summary_path = os.path.join(opt["save_path"], "val_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"count={summary['count']}\n")
        f.write(f"avg_psnr={summary['avg_psnr']:.6f}\n")
        f.write(f"avg_ssim={summary['avg_ssim']:.6f}\n")
        f.write(f"avg_msssim={summary['avg_msssim']:.6f}\n")
        f.write(f"avg_nrmse={summary['avg_nrmse']:.6f}\n")

    print(f"Results saved to: {opt['save_path']}")
    print(
        "AVG  PSNR={:.4f} dB, SSIM={:.6f}, MSSSIM={:.6f}, NRMSE={:.6f}".format(
            summary["avg_psnr"],
            summary["avg_ssim"],
            summary["avg_msssim"],
            summary["avg_nrmse"],
        )
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to .pth weight file")
    parser.add_argument("--dataset-root", type=str, required=True, help="Dataset root containing val_* folders")
    parser.add_argument(
        "--config",
        type=str,
        default=os.path.join("SSR_options", "train_recon2d_phct_etmamba_parallel.json"),
        help="Training config json used to build the network",
    )
    parser.add_argument(
        "--supervise",
        type=str,
        default="self-supervised-val",
        help="Usually keep this aligned with training, e.g. self-supervised-val",
    )
    parser.add_argument("--net-g-para1", type=str, default=None, help="Override net_G_para1")
    parser.add_argument("--net-g-para2", type=str, default=None, help="Override net_G_para2")
    parser.add_argument("--net-g-para4", type=int, default=None, help="Override net_G_para4, e.g. 40 for fast124")
    parser.add_argument("--mamba-d-state", type=int, default=None, help="Override net_G_para5.mamba_d_state")
    parser.add_argument("--mamba-expand", type=int, default=None, help="Override net_G_para5.mamba_expand")
    parser.add_argument("--mamba-mlp-ratio", type=float, default=None, help="Override net_G_para5.mamba_mlp_ratio")
    parser.add_argument("--mamba-scan-directions", type=int, default=None, help="Override net_G_para5.mamba_scan_directions")
    parser.add_argument(
        "--val-border",
        type=int,
        default=16,
        help="Same val_border meaning as training code before SIM x2 scaling",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save csv/txt results")
    args = parser.parse_args()

    opt = build_eval_opt(
        config_path=args.config,
        dataset_root=args.dataset_root,
        checkpoint_path=args.checkpoint,
        supervise=args.supervise,
        output_dir=args.output_dir,
        net_g_para1=args.net_g_para1,
        net_g_para2=args.net_g_para2,
        net_g_para4=args.net_g_para4,
        mamba_d_state=args.mamba_d_state,
        mamba_expand=args.mamba_expand,
        mamba_mlp_ratio=args.mamba_mlp_ratio,
        mamba_scan_directions=args.mamba_scan_directions,
    )
    evaluate(opt, metric_border=args.val_border * 2)


if __name__ == "__main__":
    main()
