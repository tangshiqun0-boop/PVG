# Vehicle and Human Actor Masks

This project now separates dynamic vehicle and human Gaussians in two stages:

1. Extract 2D semantic actor masks from RGB images.
2. Score 3D Gaussians against those masks and the existing dynamic masks.

The current implementation is class-level actor separation. It outputs all dynamic vehicles and all dynamic humans. It is not yet instance-level editing for one specific car or one specific person.

## 1. Extract 2D Masks

Run this from the project root:

```bash
python scripts/extract_actor_masks.py \
  --data_root dataset/084 \
  --width 960 \
  --height 640 \
  --score_thresh 0.45 \
  --person_score_thresh 0.35 \
  --mask_thresh 0.5
```

Expected outputs:

```text
dataset/084/vehicle_masks/*.png
dataset/084/human_masks/*.png
dataset/084/actor_mask_metadata/*.json
```

The extractor uses COCO Mask R-CNN classes:

```text
human: person
vehicle: bicycle, car, motorcycle, bus, truck
```

## 2. Separate 3D Actor Masks

The current recommended mode is already written into:

```text
eval_output/waymo_reconstruction/084_stage2/config.yaml
```

Run:

```bash
python separate.py \
  --config_path eval_output/waymo_reconstruction/084_stage2/config.yaml \
  --render_limit 10
```

For faster threshold checks without rendering:

```bash
python separate.py \
  --config_path eval_output/waymo_reconstruction/084_stage2/config.yaml \
  --skip_render
```

The recommended preset is:

```yaml
actor_mode: dynamic_semantic
actor_intersect_dynamic_mask: true
actor_dynamic_mask_dilate: 2
actor_probe_radius: 2
vehicle_min_visible: 3
vehicle_min_hits: 2
vehicle_min_ratio: 0.35
vehicle_mask_dilate: 2
human_min_visible: 1
human_min_hits: 1
human_min_ratio: 0.2
human_mask_dilate: 2
```

This intersects vehicle/human semantic masks with the original dynamic masks. That is stricter than pure semantic masks and removes much of the static background leakage.

## 3. Outputs

Main summary:

```text
eval_output/waymo_reconstruction/084_stage2/separation/actor_summary.json
```

3D Gaussian masks for editing:

```text
eval_output/waymo_reconstruction/084_stage2/separation/actor_gaussian_masks.pt
```

This file contains:

```text
masks.vehicle, masks.human, masks.dynamic
indices.vehicle, indices.human, indices.dynamic
```

Rendered examples:

```text
eval_output/waymo_reconstruction/084_stage2/separation/train/*_vehicle_white.png
eval_output/waymo_reconstruction/084_stage2/separation/train/*_vehicle_mask.png
eval_output/waymo_reconstruction/084_stage2/separation/train/*_human_white.png
eval_output/waymo_reconstruction/084_stage2/separation/train/*_human_mask.png
eval_output/waymo_reconstruction/084_stage2/separation/train/*_actor_deleted.png
eval_output/waymo_reconstruction/084_stage2/separation/train/*_actor_delete_compare.png
```

## 4. Current 084 Result

With `actor_mode: dynamic_semantic`, the latest checked result was:

```text
vehicle filtered Gaussians: 13026
human filtered Gaussians: 6788
dynamic filtered Gaussians: 71270
```

This is usable for class-level vehicle/human editing. For instance-level editing, the next required step is to save per-instance masks and track them across views before assigning Gaussians to `vehicle_0`, `vehicle_1`, `human_0`, etc.
