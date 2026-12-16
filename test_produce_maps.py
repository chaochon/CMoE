import argparse
import os
import time

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(description="Run CMoE inference under complete and modality-missing conditions.")
    parser.add_argument("--modality", type=str, default="rgbt", choices=["rgbt", "rgbd"], help="Task modality layout")
    parser.add_argument("--checkpoint", type=str, default="./SPNet_epoch_best.pth", help="Path to trained multi-modal checkpoint")
    parser.add_argument("--test_path", type=str, default="./datasets/RGBT/", help="Root directory containing test datasets")
    parser.add_argument(
        "--datasets",
        type=str,
        default="",
        help="Comma-separated dataset names (default: VT5000,VT1000,VT821 for rgbt; STERE1000,SIP,ReDWeb-S for rgbd)",
    )
    parser.add_argument(
        "--conditions",
        type=str,
        default="",
        help="Comma-separated conditions (default: Modality-Complete,Modality-Only-RGB,Modality-Only-T/D)",
    )
    parser.add_argument("--save_root", type=str, default="./test_maps", help="Directory to save predicted saliency maps")
    parser.add_argument("--testsize", type=int, default=384, help="Model input resolution")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="Inference device")
    parser.add_argument("--gpu_id", type=str, default="0", help="CUDA device id when CUDA_VISIBLE_DEVICES is unset")
    parser.add_argument("--amp", action="store_true", help="Enable CUDA fp16 autocast during inference")
    parser.add_argument("--max_samples", type=int, default=0, help="Optional cap on images per dataset (0 = all)")
    return parser.parse_args()


def resolve_dataset_dirs(modality: str, dataset_path: str, dataset: str, condition: str):
    base = os.path.join(dataset_path, dataset)
    if modality == "rgbt":
        test_dir = os.path.join(base, "Test") if os.path.isdir(os.path.join(base, "Test")) else base
        rgb_dir = os.path.join(test_dir, "RGB")
        gt_dir = os.path.join(test_dir, "GT")
        aux_dir = os.path.join(test_dir, "T")
        black_dir = os.path.join(test_dir, "black")
    else:
        test_dir = os.path.join(base, "test_data") if os.path.isdir(os.path.join(base, "test_data")) else base
        rgb_dir = os.path.join(test_dir, "test_images") if os.path.isdir(os.path.join(test_dir, "test_images")) else os.path.join(test_dir, "RGB")
        gt_dir = os.path.join(test_dir, "test_masks") if os.path.isdir(os.path.join(test_dir, "test_masks")) else os.path.join(test_dir, "GT")
        aux_dir = os.path.join(test_dir, "test_depth") if os.path.isdir(os.path.join(test_dir, "test_depth")) else os.path.join(test_dir, "depth")
        black_dir = os.path.join(test_dir, "black")

    zero_rgb = False
    zero_aux = False
    if condition == "Modality-Complete":
        image_root, depth_root = rgb_dir, aux_dir
    elif condition == "Modality-Only-RGB":
        image_root = rgb_dir
        if os.path.isdir(black_dir):
            depth_root = black_dir
        else:
            depth_root = aux_dir
            zero_aux = True
    elif condition in ("Modality-Only-T", "Modality-Only-D"):
        depth_root = aux_dir
        if os.path.isdir(black_dir):
            image_root = black_dir
        else:
            image_root = rgb_dir
            zero_rgb = True
    else:
        raise ValueError(f"Unsupported condition: {condition}")

    return (
        os.path.join(image_root, ""),
        os.path.join(gt_dir, ""),
        os.path.join(depth_root, ""),
        zero_rgb,
        zero_aux,
    )


def main():
    opt = parse_args()
    if "CUDA_VISIBLE_DEVICES" not in os.environ and opt.gpu_id:
        os.environ["CUDA_VISIBLE_DEVICES"] = opt.gpu_id

    import torch
    import torch.nn.functional as F
    from Models.data_multi import test_dataset
    from Models.model_multi import Net
    from Models.train_utils import autocast_ctx

    if opt.device == "cpu":
        device = torch.device("cpu")
    elif opt.device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is not available.")
        device = torch.device("cuda")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    use_amp = bool(opt.amp and device.type == "cuda")

    model = Net()
    if opt.checkpoint:
        ckpt = torch.load(opt.checkpoint, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict) and "model" in ckpt and isinstance(ckpt["model"], dict):
            ckpt = ckpt["model"]
        cleaned = {(k[len("module.") :] if k.startswith("module.") else k): v for k, v in ckpt.items()}
        model.load_state_dict(cleaned, strict=True)
        print(f"Loaded checkpoint: {opt.checkpoint}", flush=True)
    else:
        print("Warning: running with randomly initialized weights (--checkpoint empty).", flush=True)

    model.to(device)
    model.eval()

    if opt.datasets.strip():
        test_datasets = [d.strip() for d in opt.datasets.split(",") if d.strip()]
    else:
        test_datasets = ["VT5000", "VT1000", "VT821"] if opt.modality == "rgbt" else ["STERE1000", "SIP", "ReDWeb-S"]

    if opt.conditions.strip():
        conditions = [c.strip() for c in opt.conditions.split(",") if c.strip()]
    else:
        aux_cond = "Modality-Only-T" if opt.modality == "rgbt" else "Modality-Only-D"
        conditions = ["Modality-Complete", "Modality-Only-RGB", aux_cond]

    # Normalized ImageNet zero value when simulating a black RGB image in memory
    rgb_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    rgb_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    black_rgb_norm = (0.0 - rgb_mean) / rgb_std

    with torch.no_grad():
        for con in conditions:
            for dataset in test_datasets:
                save_path = os.path.join(opt.save_root, con, dataset)
                os.makedirs(save_path, exist_ok=True)
                image_root, gt_root, depth_root, zero_rgb, zero_aux = resolve_dataset_dirs(
                    opt.modality, opt.test_path, dataset, con
                )
                test_loader = test_dataset(image_root, gt_root, depth_root, opt.testsize)
                img_num = min(test_loader.size, opt.max_samples) if opt.max_samples > 0 else test_loader.size
                time_s = time.time()
                for idx in range(img_num):
                    image, gt, depth, name, _ = test_loader.load_data()
                    gt = np.asarray(gt, np.float32)
                    image = image.to(device)
                    depth = depth.to(device)
                    if zero_rgb:
                        image = black_rgb_norm.expand_as(image)
                    if zero_aux:
                        depth = torch.zeros_like(depth)

                    with autocast_ctx(device, use_amp):
                        pre_res = model(image, depth, "test")
                    res = F.interpolate(pre_res[0].float(), size=gt.shape, mode="bilinear", align_corners=False)
                    res = res.sigmoid().cpu().numpy().squeeze()
                    res = (res - res.min()) / (res.max() - res.min() + 1e-8)

                    out_file = os.path.join(save_path, name)
                    cv2.imwrite(out_file, np.uint8(res * 255))
                    if (idx + 1) % 200 == 0 or (idx + 1) == img_num:
                        print(f"[{con}][{dataset}] {idx + 1}/{img_num} -> {out_file}", flush=True)

                elapsed = max(1e-6, time.time() - time_s)
                print(f"[{con}][{dataset}] Done {img_num} images | speed: {img_num / elapsed:.2f} FPS", flush=True)

    print("Test Done!", flush=True)


if __name__ == "__main__":
    main()