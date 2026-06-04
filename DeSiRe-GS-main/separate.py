#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import glob
import os
import json
import torch
import torch.nn.functional as F
import numpy as np
from gaussian_renderer import get_renderer
from scene import Scene, GaussianModel, EnvLight
from utils.general_utils import seed_everything
from tqdm import tqdm
from argparse import ArgumentParser
from torchvision.utils import save_image
from omegaconf import OmegaConf
from pprint import pformat
from PIL import Image
EPS = 1e-5

ACTOR_PRESETS = {
    "semantic": {
        "actor_intersect_dynamic_mask": False,
        "actor_probe_radius": 2,
        "vehicle_min_visible": 5,
        "vehicle_min_hits": 4,
        "vehicle_min_ratio": 0.55,
        "vehicle_mask_dilate": 2,
        "human_min_visible": 2,
        "human_min_hits": 1,
        "human_min_ratio": 0.25,
        "human_mask_dilate": 2,
    },
    "dynamic_semantic": {
        "actor_intersect_dynamic_mask": True,
        "actor_dynamic_mask_dilate": 2,
        "actor_probe_radius": 2,
        "vehicle_min_visible": 3,
        "vehicle_min_hits": 2,
        "vehicle_min_ratio": 0.35,
        "vehicle_mask_dilate": 2,
        "human_min_visible": 1,
        "human_min_hits": 1,
        "human_min_ratio": 0.2,
        "human_mask_dilate": 2,
    },
}

def apply_actor_preset(cfg, force=False):
    actor_mode = getattr(cfg, "actor_mode", None)
    if actor_mode in (None, "custom"):
        return cfg
    if actor_mode not in ACTOR_PRESETS:
        raise ValueError(f"Unknown actor_mode={actor_mode!r}. Available: {sorted(ACTOR_PRESETS)} or 'custom'.")
    preset = OmegaConf.create(ACTOR_PRESETS[actor_mode])
    if force:
        return OmegaConf.merge(cfg, preset, {"actor_mode": actor_mode})
    return OmegaConf.merge(preset, cfg)

@torch.no_grad()
def _get_cfg(name, default):
    return getattr(args, name, default) if "args" in globals() else default

@torch.no_grad()
def _dilate_mask(mask, pixels):
    if pixels <= 0:
        return mask
    kernel = 2 * pixels + 1
    dilated = F.max_pool2d(mask.float()[None], kernel_size=kernel, stride=1, padding=pixels)[0]
    return dilated > 0

@torch.no_grad()
def _load_actor_mask(viewpoint, actor_name):
    source_path = _get_cfg("source_path", None)
    if actor_name == "dynamic":
        return viewpoint.dynamic_mask
    if source_path is None:
        return None

    candidates = [
        os.path.join(source_path, f"{actor_name}_masks", f"{viewpoint.image_name}.png"),
        os.path.join(source_path, "actor_masks", actor_name, f"{viewpoint.image_name}.png"),
        os.path.join(source_path, "actor_masks", f"{viewpoint.image_name}_{actor_name}.png"),
    ]
    for mask_path in candidates:
        if os.path.exists(mask_path):
            mask = Image.open(mask_path).convert("L")
            mask = mask.resize((viewpoint.image_width, viewpoint.image_height), Image.NEAREST)
            mask = torch.from_numpy(np.array(mask)).to("cuda")
            return mask[None] > 0
    return None

@torch.no_grad()
def _build_base_dynamic_mask(gaussians):
    static_height = _get_cfg("separate_static_height", -0.5)
    temporal_threshold = _get_cfg("separate_scaling_t", 0.2)
    velocity_threshold = _get_cfg("separate_velocity", None)

    # World z is upward after the loader transform in this project. High off-ground
    # structures are treated as static background unless there is strong actor evidence.
    high_static_mask = gaussians.get_xyz[:, 2] < static_height
    temporal_dynamic = gaussians.get_scaling_t[:, 0] <= temporal_threshold
    if velocity_threshold is None:
        velocity_dynamic = torch.zeros_like(temporal_dynamic)
    else:
        velocity_dynamic = gaussians.get_inst_velocity.norm(dim=1) >= velocity_threshold
    return (temporal_dynamic | velocity_dynamic) & ~high_static_mask

@torch.no_grad()
def build_actor_mask(gaussians, cameras, base_dynamic_mask, actor_name, min_visible, min_hits, min_ratio, dilate_pixels):
    hit_count = torch.zeros_like(base_dynamic_mask, dtype=torch.float32)
    visible_count = torch.zeros_like(base_dynamic_mask, dtype=torch.float32)
    views_with_masks = 0
    max_probe_radius = _get_cfg("actor_probe_radius", 4)
    for viewpoint in tqdm(cameras, desc=f"Scoring {actor_name} Gaussians"):
        actor_mask = _load_actor_mask(viewpoint, actor_name)
        if actor_mask is None:
            continue
        views_with_masks += 1
        actor_mask = _dilate_mask(actor_mask, dilate_pixels).squeeze()
        if actor_name in ("vehicle", "human") and _get_cfg("actor_intersect_dynamic_mask", False):
            if viewpoint.dynamic_mask is None:
                continue
            dynamic_prior = _dilate_mask(viewpoint.dynamic_mask, _get_cfg("actor_dynamic_mask_dilate", 2)).squeeze()
            actor_mask = actor_mask & dynamic_prior

        means3D = gaussians.get_xyz_SHM(viewpoint.timestamp)
        pts_in_cam = means3D @ viewpoint.world_view_transform[:3, :3] + viewpoint.world_view_transform[3, :3]
        z = pts_in_cam[:, 2]
        u = pts_in_cam[:, 0] * viewpoint.fx / z + viewpoint.cx
        v = pts_in_cam[:, 1] * viewpoint.fy / z + viewpoint.cy
        x = u.round().long()
        y = v.round().long()
        visible = (z > 0.1) & (x >= 0) & (x < viewpoint.image_width) & (y >= 0) & (y < viewpoint.image_height)
        visible_count[visible] += 1
        visible_idx = visible.nonzero(as_tuple=False).squeeze(-1)
        if visible_idx.numel() == 0:
            continue

        # Probe a small screen-space cross instead of a single rounded center.
        # This is still approximate, but it is far less brittle for thin humans
        # and vehicle boundaries.
        probe_radius = (
            gaussians.get_scaling.max(dim=1).values[visible_idx]
            * max(float(viewpoint.fx), float(viewpoint.fy))
            / z[visible_idx].clamp_min(0.1)
        ).round().long().clamp(1, max_probe_radius)
        xs = x[visible_idx]
        ys = y[visible_idx]
        sample_x = torch.stack([xs, xs + probe_radius, xs - probe_radius, xs, xs], dim=0)
        sample_y = torch.stack([ys, ys, ys, ys + probe_radius, ys - probe_radius], dim=0)
        in_bounds = (
            (sample_x >= 0) & (sample_x < viewpoint.image_width)
            & (sample_y >= 0) & (sample_y < viewpoint.image_height)
        )
        sample_x = sample_x.clamp(0, viewpoint.image_width - 1)
        sample_y = sample_y.clamp(0, viewpoint.image_height - 1)
        hits = (actor_mask[sample_y, sample_x] & in_bounds).any(dim=0)
        hit_count[visible_idx] += hits.float()

    evidence_ratio = hit_count / visible_count.clamp_min(1.0)
    opacity_ok = gaussians.get_opacity[:, 0] > 0.02
    scale_ok = gaussians.get_scaling.max(dim=1).values < 0.2
    evidence_ok = (visible_count >= min_visible) & (hit_count >= min_hits) & (evidence_ratio >= min_ratio)
    filtered_mask = base_dynamic_mask & evidence_ok & opacity_ok & scale_ok
    summary = {
        "actor": actor_name,
        "actor_mode": _get_cfg("actor_mode", "custom"),
        "intersect_dynamic_mask": bool(_get_cfg("actor_intersect_dynamic_mask", False)) if actor_name in ("vehicle", "human") else False,
        "views_with_masks": views_with_masks,
        "base_candidates": int(base_dynamic_mask.sum().item()),
        "filtered_gaussians": int(filtered_mask.sum().item()),
        "mean_visible_count": float(visible_count.float().mean().item()),
        "mean_hit_ratio_on_filtered": float(evidence_ratio[filtered_mask].mean().item()) if filtered_mask.any() else 0.0,
        "min_visible": min_visible,
        "min_hits": min_hits,
        "min_ratio": min_ratio,
        "dilate_pixels": dilate_pixels,
    }
    print(json.dumps(summary, indent=2))
    return filtered_mask, summary

def _actor_specs():
    return [
        {
            "actor_name": "vehicle",
            "min_visible": _get_cfg("vehicle_min_visible", 3),
            "min_hits": _get_cfg("vehicle_min_hits", 2),
            "min_ratio": _get_cfg("vehicle_min_ratio", 0.3),
            "dilate_pixels": _get_cfg("vehicle_mask_dilate", 5),
        },
        {
            "actor_name": "human",
            "min_visible": _get_cfg("human_min_visible", 1),
            "min_hits": _get_cfg("human_min_hits", 1),
            "min_ratio": _get_cfg("human_min_ratio", 0.15),
            "dilate_pixels": _get_cfg("human_mask_dilate", 3),
        },
        {
            "actor_name": "dynamic",
            "min_visible": _get_cfg("dynamic_min_visible", 2),
            "min_hits": _get_cfg("dynamic_min_hits", 1),
            "min_ratio": _get_cfg("dynamic_min_ratio", 0.25),
            "dilate_pixels": _get_cfg("dynamic_mask_dilate", 3),
        },
    ]

@torch.no_grad()
def separation(scene : Scene, renderFunc, renderArgs, env_map=None):
    scale = scene.resolution_scales[0]
    validation_configs = ({'name': 'test', 'cameras': scene.getTestCameras(scale=scale)},
                            {'name': 'train', 'cameras': scene.getTrainCameras()})
    
    base_dynamic_mask = _build_base_dynamic_mask(gaussians)
    static_mask = ~base_dynamic_mask
    actor_masks = {}
    summaries = []
    for spec in _actor_specs():
        actor_mask, summary = build_actor_mask(gaussians, scene.getTrainCameras(), base_dynamic_mask, **spec)
        actor_masks[spec["actor_name"]] = actor_mask
        summaries.append(summary)

    editable_actor_names = _get_cfg("editable_actor_names", ["vehicle", "human"])
    actor_union_mask = torch.zeros_like(base_dynamic_mask)
    for actor_name in editable_actor_names:
        if actor_name in actor_masks:
            actor_union_mask |= actor_masks[actor_name]
    actor_deleted_mask = ~actor_union_mask

    with open(os.path.join(args.model_path, "separation", "actor_summary.json"), "w") as f:
        json.dump(summaries, f, indent=2)
    actor_mask_payload = {
        "actor_mode": _get_cfg("actor_mode", "custom"),
        "editable_actor_names": editable_actor_names,
        "summary": summaries,
        "masks": {actor_name: mask.detach().cpu() for actor_name, mask in actor_masks.items()},
        "indices": {
            actor_name: mask.nonzero(as_tuple=False).squeeze(-1).detach().cpu()
            for actor_name, mask in actor_masks.items()
        },
    }
    torch.save(actor_mask_payload, os.path.join(args.model_path, "separation", "actor_gaussian_masks.pt"))

    if _get_cfg("skip_render", False):
        print("Skipping render because skip_render=True.")
        return

    render_limit = _get_cfg("render_limit", 0)
    for config in validation_configs:
        if config['cameras'] and len(config['cameras']) > 0:
            outdir = os.path.join(args.model_path, "separation", config['name'])
            os.makedirs(outdir,exist_ok=True)
            cameras = config["cameras"][:render_limit] if render_limit and render_limit > 0 else config["cameras"]
            for idx, viewpoint in enumerate(tqdm(cameras)):
                render_pkg = renderFunc(viewpoint, scene.gaussians, *renderArgs, env_map=env_map)
                render_pkg_static = renderFunc(viewpoint, scene.gaussians, *renderArgs, env_map=env_map, mask=static_mask)
                render_pkg_dynamic = renderFunc(viewpoint, scene.gaussians, *renderArgs, env_map=env_map, mask=base_dynamic_mask)
                render_pkg_actor_deleted = renderFunc(viewpoint, scene.gaussians, *renderArgs, env_map=env_map, mask=actor_deleted_mask)

                image = torch.clamp(render_pkg["render"], 0.0, 1.0)
                image_static = torch.clamp(render_pkg_static["render"], 0.0, 1.0)
                image_dynamic = torch.clamp(render_pkg_dynamic["render"], 0.0, 1.0)
                image_actor_deleted = torch.clamp(render_pkg_actor_deleted["render"], 0.0, 1.0)
                image_actor_delete_compare = torch.cat([image, image_actor_deleted], dim=2)
                dynamic_alpha = torch.clamp(render_pkg_dynamic["alpha"], 0.0, 1.0)
                dynamic_mask = dynamic_alpha.repeat(3, 1, 1)
                dynamic_white = image_dynamic * dynamic_mask + torch.ones_like(image_dynamic) * (1.0 - dynamic_mask)
                overlay_color = torch.tensor([1.0, 0.25, 0.0], device=image.device).view(3, 1, 1)
                image_overlay = image * (1.0 - 0.45 * dynamic_mask) + overlay_color * (0.45 * dynamic_mask)

                save_image(image, os.path.join(outdir, f"{viewpoint.colmap_id:03d}.png"))
                save_image(image_static, os.path.join(outdir, f"{viewpoint.colmap_id:03d}_static.png"))
                save_image(image_dynamic, os.path.join(outdir, f"{viewpoint.colmap_id:03d}_dynamic.png"))
                save_image(image_actor_deleted, os.path.join(outdir, f"{viewpoint.colmap_id:03d}_actor_deleted.png"))
                save_image(image_actor_delete_compare, os.path.join(outdir, f"{viewpoint.colmap_id:03d}_actor_delete_compare.png"))
                save_image(dynamic_white, os.path.join(outdir, f"{viewpoint.colmap_id:03d}_dynamic_white.png"))
                save_image(dynamic_mask, os.path.join(outdir, f"{viewpoint.colmap_id:03d}_dynamic_mask.png"))
                save_image(image_overlay, os.path.join(outdir, f"{viewpoint.colmap_id:03d}_dynamic_overlay.png"))

                for actor_name, actor_mask in actor_masks.items():
                    render_pkg_actor = renderFunc(viewpoint, scene.gaussians, *renderArgs, env_map=env_map, mask=actor_mask)
                    image_actor = torch.clamp(render_pkg_actor["render"], 0.0, 1.0)
                    actor_alpha = torch.clamp(render_pkg_actor["alpha"], 0.0, 1.0)
                    actor_alpha_rgb = actor_alpha.repeat(3, 1, 1)
                    actor_white = image_actor * actor_alpha_rgb + torch.ones_like(image_actor) * (1.0 - actor_alpha_rgb)
                    save_image(actor_white, os.path.join(outdir, f"{viewpoint.colmap_id:03d}_{actor_name}_white.png"))
                    save_image(actor_alpha_rgb, os.path.join(outdir, f"{viewpoint.colmap_id:03d}_{actor_name}_mask.png"))


if __name__ == "__main__":
    # Set up command line argument parser
    parser = ArgumentParser(description="Training script parameters")
    parser.add_argument("--config_path", type=str, required=True)
    parser.add_argument("--actor_mode", type=str, default=None, choices=["semantic", "dynamic_semantic", "custom"])
    parser.add_argument("--skip_render", action="store_true")
    parser.add_argument("--render_limit", type=int, default=0)
    params, overrides = parser.parse_known_args()
    
    args = OmegaConf.load(params.config_path)
    if params.actor_mode is not None:
        args.actor_mode = params.actor_mode
    args = apply_actor_preset(args, force=params.actor_mode is not None)
    if overrides:
        args = OmegaConf.merge(args, OmegaConf.from_dotlist(overrides))
    args.skip_render = params.skip_render
    args.render_limit = params.render_limit
    args.resolution_scales = args.resolution_scales[:1]
    print('Configurations:\n {}'.format(pformat(OmegaConf.to_container(args, resolve=True, throw_on_missing=True))))
 

    seed_everything(args.seed)

    sep_path = os.path.join(args.model_path, 'separation')
    os.makedirs(sep_path, exist_ok=True)
    
    gaussians = GaussianModel(args)
    scene = Scene(args, gaussians, shuffle=False)
    
    if args.env_map_res > 0:
        env_map = EnvLight(resolution=args.env_map_res).cuda()
        env_map.training_setup(args)
    else:
        env_map = None

    checkpoints = glob.glob(os.path.join(args.model_path, "chkpnt*.pth"))
    assert len(checkpoints) > 0, "No checkpoints found."
    checkpoint = sorted(checkpoints, key=lambda x: int(x.split("chkpnt")[-1].split(".")[0]))[-1]
    print(f"Loading checkpoint {checkpoint}")
    (model_params, first_iter) = torch.load(checkpoint)
    gaussians.restore(model_params, args)
    
    if env_map is not None:
        env_checkpoint = os.path.join(os.path.dirname(checkpoint), 
                                    os.path.basename(checkpoint).replace("chkpnt", "env_light_chkpnt"))
        (light_params, _) = torch.load(env_checkpoint)
        env_map.restore(light_params)
    
    bg_color = [1, 1, 1] if args.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    render_func, _ = get_renderer(args.render_type)
    separation(scene, render_func, (args, background), env_map=env_map)

    print("Rendering statics and dynamics complete.")
