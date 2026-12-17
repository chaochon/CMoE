import argparse
import csv
import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import cv2
import numpy as np
from py_sod_metrics import Emeasure, Fmeasure, MAE, Smeasure, WeightedFmeasure
from tqdm import tqdm


VALID_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def index_images_by_stem(directory: str) -> dict:
    mapping = {}
    for fname in sorted(os.listdir(directory)):
        full = os.path.join(directory, fname)
        if not os.path.isfile(full):
            continue
        stem, ext = os.path.splitext(fname)
        if ext.lower() in VALID_EXTS:
            mapping[stem] = full
    return mapping


def evaluate_pair(pred_dir: str, gt_dir: str, desc: str = "", show_progress: bool = True) -> dict:
    warnings.filterwarnings("ignore", category=UserWarning, module="py_sod_metrics")
    gt_map = index_images_by_stem(gt_dir)
    pred_map = index_images_by_stem(pred_dir)
    common_stems = sorted(set(gt_map.keys()) & set(pred_map.keys()))
    if not common_stems:
        raise RuntimeError(f"No matching image stems found between pred_dir={pred_dir} and gt_dir={gt_dir}")

    sm = Smeasure()
    em = Emeasure()
    fm = Fmeasure()
    wfm = WeightedFmeasure()
    mae = MAE()

    iterator = tqdm(common_stems, desc=desc or os.path.basename(pred_dir), leave=False) if show_progress else common_stems
    for stem in iterator:
        gt = cv2.imread(gt_map[stem], cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(pred_map[stem], cv2.IMREAD_GRAYSCALE)
        if gt is None or pred is None:
            raise RuntimeError(f"Failed to read image pair for stem '{stem}'")
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]), interpolation=cv2.INTER_LINEAR)

        sm.step(pred=pred, gt=gt)
        em.step(pred=pred, gt=gt)
        fm.step(pred=pred, gt=gt)
        wfm.step(pred=pred, gt=gt)
        mae.step(pred=pred, gt=gt)

    sm_res = sm.get_results()
    em_res = em.get_results()
    fm_res = fm.get_results()
    wfm_res = wfm.get_results()
    mae_res = mae.get_results()

    em_curve = em_res["em"]["curve"]
    fm_curve = fm_res["fm"]["curve"]

    return {
        "num_images": len(common_stems),
        "Smeasure": float(sm_res["sm"]),
        "adpEm": float(em_res["em"]["adp"]),
        "meanEm": float(np.mean(em_curve)),
        "maxEm": float(np.max(em_curve)),
        "adpFm": float(fm_res["fm"]["adp"]),
        "meanFm": float(np.mean(fm_curve)),
        "maxFm": float(np.max(fm_curve)),
        "wFm": float(wfm_res["wfm"]),
        "MAE": float(mae_res["mae"]),
    }


def _eval_task(task: tuple) -> dict:
    order_idx, con, ds, pred_dir, gt_dir = task
    res = evaluate_pair(pred_dir, gt_dir, desc=f"{con}/{ds}", show_progress=False)
    return {"_order": order_idx, "condition": con, "dataset": ds, **res}


def resolve_gt_dir(gt_root: str, dataset: str, modality: str) -> str:
    candidates = (
        [
            os.path.join(gt_root, dataset, "Test", "GT"),
            os.path.join(gt_root, dataset, "GT"),
        ]
        if modality == "rgbt"
        else [
            os.path.join(gt_root, dataset, "test_data", "test_masks"),
            os.path.join(gt_root, dataset, "Test", "GT"),
            os.path.join(gt_root, dataset, "GT"),
        ]
    )
    for c in candidates:
        if os.path.isdir(c):
            return c
    raise FileNotFoundError(f"Could not locate GT directory for dataset '{dataset}' under '{gt_root}'")


def print_table(rows: list) -> None:
    headers = ["Condition", "Dataset", "N", "Sm", "meanEm", "adpEm", "meanFm", "adpFm", "wFm", "MAE"]
    print()
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for r in rows:
        print(
            "| {condition} | {dataset} | {num_images} | {Smeasure:.4f} | {meanEm:.4f} | {adpEm:.4f} | "
            "{meanFm:.4f} | {adpFm:.4f} | {wFm:.4f} | {MAE:.4f} |".format(**r)
        )
    print()


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate CMoE saliency maps in pure Python (py_sod_metrics).")
    # Single-pair mode
    parser.add_argument("--pred_dir", type=str, default="", help="Single prediction directory (single-pair mode)")
    parser.add_argument("--gt_dir", type=str, default="", help="Single ground-truth directory (single-pair mode)")
    # Batch mode (matches test_produce_maps.py output layout)
    parser.add_argument("--pred_root", type=str, default="./test_maps", help="Root prediction directory containing condition/dataset folders")
    parser.add_argument("--gt_root", type=str, default="./datasets/RGBT", help="Root dataset directory containing GT masks")
    parser.add_argument("--modality", type=str, default="rgbt", choices=["rgbt", "rgbd"], help="Task modality")
    parser.add_argument("--datasets", type=str, default="", help="Comma-separated datasets (default: VT5000,VT1000,VT821 for rgbt)")
    parser.add_argument("--conditions", type=str, default="", help="Comma-separated conditions (default: auto-detected or all 3)")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="Parallel worker processes for batch evaluation")
    parser.add_argument("--out_csv", type=str, default="", help="Optional CSV file path to save evaluation summary")
    return parser.parse_args()


def main():
    args = parse_args()
    rows = []

    if args.pred_dir and args.gt_dir:
        res = evaluate_pair(args.pred_dir, args.gt_dir, desc="eval", show_progress=True)
        rows.append({"condition": "Single", "dataset": os.path.basename(os.path.normpath(args.pred_dir)), **res})
    else:
        if args.datasets.strip():
            datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
        else:
            datasets = ["VT5000", "VT1000", "VT821"] if args.modality == "rgbt" else ["STERE1000", "SIP", "ReDWeb-S"]

        if args.conditions.strip():
            conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
        else:
            aux_cond = "Modality-Only-T" if args.modality == "rgbt" else "Modality-Only-D"
            conditions = ["Modality-Complete", "Modality-Only-RGB", aux_cond]

        tasks = []
        idx = 0
        for con in conditions:
            for ds in datasets:
                pred_dir = os.path.join(args.pred_root, con, ds)
                if not os.path.isdir(pred_dir):
                    print(f"[Skip] Prediction directory not found: {pred_dir}")
                    continue
                gt_dir = resolve_gt_dir(args.gt_root, ds, args.modality)
                tasks.append((idx, con, ds, pred_dir, gt_dir))
                idx += 1

        workers = max(1, min(args.workers, len(tasks))) if tasks else 1
        if workers > 1 and len(tasks) > 1:
            print(f"Evaluating {len(tasks)} dataset/condition pairs using {workers} parallel workers...", flush=True)
            completed = []
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_eval_task, t): t for t in tasks}
                for fut in as_completed(futs):
                    row = fut.result()
                    completed.append(row)
                    print(
                        f"[Done] {row['condition']}/{row['dataset']} (N={row['num_images']}): "
                        f"Sm={row['Smeasure']:.4f} meanEm={row['meanEm']:.4f} wFm={row['wFm']:.4f} MAE={row['MAE']:.4f}",
                        flush=True,
                    )
            completed.sort(key=lambda r: r["_order"])
            for r in completed:
                r.pop("_order", None)
            rows.extend(completed)
        else:
            for _, con, ds, pred_dir, gt_dir in tasks:
                res = evaluate_pair(pred_dir, gt_dir, desc=f"{con}/{ds}", show_progress=True)
                rows.append({"condition": con, "dataset": ds, **res})

    if not rows:
        raise RuntimeError("No datasets were evaluated. Check --pred_root/--gt_root or --pred_dir/--gt_dir.")

    print_table(rows)

    if args.out_csv:
        os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)), exist_ok=True)
        fieldnames = [
            "condition", "dataset", "num_images",
            "Smeasure", "meanEm", "adpEm", "maxEm",
            "meanFm", "adpFm", "maxFm", "wFm", "MAE",
        ]
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"Saved evaluation summary to {args.out_csv}")


if __name__ == "__main__":
    main()
