import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def mask_area_stats(paths):
    values = []
    for path in sorted(paths):
        mask = np.asarray(Image.open(path).convert("L")) > 0
        values.append(float(mask.mean()))
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "nonempty": int((arr > 0).sum()),
        "mean_area": float(arr.mean()),
        "median_area": float(np.median(arr)),
        "p95_area": float(np.percentile(arr, 95)),
        "max_area": float(arr.max()),
    }


def rendered_mask_stats(paths):
    values = []
    for path in sorted(paths):
        mask = np.asarray(Image.open(path).convert("L")) > 2
        values.append(float(mask.mean()))
    if not values:
        return {"count": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean_nonzero": float(arr.mean()),
        "median_nonzero": float(np.median(arr)),
        "p95_nonzero": float(np.percentile(arr, 95)),
        "max_nonzero": float(arr.max()),
    }


def gaussian_mask_stats(mask_path):
    payload = torch.load(mask_path, map_location="cpu")
    masks = payload["masks"]
    total = next(iter(masks.values())).numel()
    stats = {
        "actor_mode": payload.get("actor_mode", "unknown"),
        "total_gaussians": int(total),
        "actors": {},
        "overlap": {},
    }
    for name, mask in masks.items():
        count = int(mask.sum().item())
        stats["actors"][name] = {
            "count": count,
            "fraction": float(count / total),
        }

    names = sorted(masks.keys())
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            inter = int((masks[left] & masks[right]).sum().item())
            union = int((masks[left] | masks[right]).sum().item())
            stats["overlap"][f"{left}_vs_{right}"] = {
                "intersection": inter,
                "iou": float(inter / union) if union else 0.0,
            }
    return stats


def main():
    parser = argparse.ArgumentParser(description="Summarize actor mask quality indicators.")
    parser.add_argument("--data_root", type=Path, default=Path("dataset/084"))
    parser.add_argument("--separation_root", type=Path, default=Path("eval_output/waymo_reconstruction/084_stage2/separation"))
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    summary_path = args.separation_root / "actor_summary.json"
    gaussian_mask_path = args.separation_root / "actor_gaussian_masks.pt"
    render_root = args.separation_root / args.split

    report = {
        "data_root": str(args.data_root),
        "separation_root": str(args.separation_root),
        "two_d_masks": {
            "vehicle": mask_area_stats((args.data_root / "vehicle_masks").glob("*.png")),
            "human": mask_area_stats((args.data_root / "human_masks").glob("*.png")),
            "dynamic": mask_area_stats((args.data_root / "dynamic_masks").glob("*.png")),
        },
        "actor_summary": json.loads(summary_path.read_text()) if summary_path.exists() else None,
        "gaussian_masks": gaussian_mask_stats(gaussian_mask_path) if gaussian_mask_path.exists() else None,
        "rendered_masks": {
            "vehicle": rendered_mask_stats(render_root.glob("*_vehicle_mask.png")),
            "human": rendered_mask_stats(render_root.glob("*_human_mask.png")),
            "dynamic": rendered_mask_stats(render_root.glob("*_dynamic_mask.png")),
        },
    }

    text = json.dumps(report, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
