import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from torchvision.models.detection import (
    MaskRCNN_ResNet50_FPN_V2_Weights,
    maskrcnn_resnet50_fpn_v2,
)
from torchvision.transforms import functional as TF


COCO_LABELS = {
    1: "person",
    2: "bicycle",
    3: "car",
    4: "motorcycle",
    6: "bus",
    8: "truck",
}

ACTOR_GROUPS = {
    "human": {1},
    "vehicle": {2, 3, 4, 6, 8},
}


def parse_args():
    parser = argparse.ArgumentParser(description="Extract vehicle and human masks with COCO Mask R-CNN.")
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--image_dir", type=str, default="images")
    parser.add_argument("--width", type=int, default=960)
    parser.add_argument("--height", type=int, default=640)
    parser.add_argument("--score_thresh", type=float, default=0.45)
    parser.add_argument("--person_score_thresh", type=float, default=0.35)
    parser.add_argument("--mask_thresh", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def load_model(device):
    weights = MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = maskrcnn_resnet50_fpn_v2(weights=weights)
    model.eval().to(device)
    return model


def image_to_tensor(path, size, device):
    image = Image.open(path).convert("RGB")
    image = image.resize(size, Image.BILINEAR)
    return TF.to_tensor(image).to(device), image


def add_instance_to_masks(output, masks, metadata, args):
    labels = output["labels"].detach().cpu().numpy()
    scores = output["scores"].detach().cpu().numpy()
    boxes = output["boxes"].detach().cpu().numpy()
    pred_masks = output["masks"].detach().cpu().numpy()[:, 0]

    for idx, (label, score, box, pred_mask) in enumerate(zip(labels, scores, boxes, pred_masks)):
        label = int(label)
        if label not in COCO_LABELS:
            continue
        threshold = args.person_score_thresh if label == 1 else args.score_thresh
        if float(score) < threshold:
            continue
        binary = pred_mask >= args.mask_thresh
        if not binary.any():
            continue

        for actor_name, label_set in ACTOR_GROUPS.items():
            if label in label_set:
                masks[actor_name] |= binary

        metadata.append(
            {
                "instance_index": int(idx),
                "label_id": label,
                "label": COCO_LABELS[label],
                "score": float(score),
                "box_xyxy": [float(x) for x in box],
                "area": int(binary.sum()),
            }
        )


def save_mask(mask, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((mask.astype(np.uint8) * 255)).save(path)


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    image_root = args.data_root / args.image_dir
    image_paths = sorted([p for p in image_root.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if args.limit > 0:
        image_paths = image_paths[: args.limit]

    for actor_name in ACTOR_GROUPS:
        (args.data_root / f"{actor_name}_masks").mkdir(parents=True, exist_ok=True)
    metadata_root = args.data_root / "actor_mask_metadata"
    metadata_root.mkdir(parents=True, exist_ok=True)

    model = load_model(device)
    size = (args.width, args.height)

    with torch.no_grad():
        for image_path in tqdm(image_paths, desc="Extracting actor masks"):
            stem = image_path.stem
            out_paths = {name: args.data_root / f"{name}_masks" / f"{stem}.png" for name in ACTOR_GROUPS}
            meta_path = metadata_root / f"{stem}.json"
            if not args.overwrite and all(path.exists() for path in out_paths.values()) and meta_path.exists():
                continue

            tensor, _ = image_to_tensor(image_path, size, device)
            output = model([tensor])[0]

            masks = {name: np.zeros((args.height, args.width), dtype=bool) for name in ACTOR_GROUPS}
            metadata = []
            add_instance_to_masks(output, masks, metadata, args)

            for actor_name, mask in masks.items():
                save_mask(mask, out_paths[actor_name])
            with open(meta_path, "w") as f:
                json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    main()
