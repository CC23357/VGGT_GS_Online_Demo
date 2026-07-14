import argparse
import json
import os
import threading
import time
from types import SimpleNamespace
from typing import Dict, Optional

import nerfview
import numpy as np
import torch
import viser
import viser.transforms as viser_tf
from gsplat.rendering import rasterization
from sklearn.neighbors import NearestNeighbors
import tqdm

from online_keyframe_mapper import (
    clamp_splats_,
    concat_submaps,
    load_image,
    make_optimizers,
    merge_for_render,
    rasterize_current,
    reconstruction_loss,
    regularization_loss,
    sample_splats_to_device,
    splats_to_cpu,
    train_submap,
    transform_splats,
)
from utils import set_random_seed


class BundleParser:
    """Parser-like adapter for one VGGT-SLAM streamed submap bundle."""

    def __init__(self, bundle_path: str):
        data = np.load(bundle_path, allow_pickle=True)
        self.bundle_path = bundle_path
        self.submap_id = int(data["submap_id"])
        self.image_paths = [str(path) for path in data["image_paths"]]
        self.image_names = [str(name) for name in data["image_names"]]
        self.camtoworlds = data["camtoworlds"].astype(np.float32)
        self.T_world_submap = (
            data["T_world_submap"].astype(np.float32)
            if "T_world_submap" in data.files
            else self.camtoworlds[0].astype(np.float32)
        )
        self.points = data["points"].astype(np.float32)
        self.points_rgb = data["points_rgb"].astype(np.uint8)

        Ks = data["Ks"].astype(np.float32)
        self.Ks = Ks
        self.widths = data["widths"].astype(np.int32)
        self.heights = data["heights"].astype(np.int32)
        self.camera_ids = list(range(len(self.image_paths)))
        self.Ks_dict = {idx: Ks[idx] for idx in self.camera_ids}
        self.imsize_dict = {
            idx: (int(self.widths[idx]), int(self.heights[idx]))
            for idx in self.camera_ids
        }
        self.scene_scale = self._estimate_scene_scale()

    def _estimate_scene_scale(self):
        if len(self.points) > 1:
            lo, hi = np.percentile(self.points, [5, 95], axis=0)
            scale = float(np.linalg.norm(hi - lo))
            if np.isfinite(scale) and scale > 1e-6:
                return scale
        centers = self.camtoworlds[:, :3, 3]
        if len(centers) > 1:
            scale = float(np.linalg.norm(centers.max(axis=0) - centers.min(axis=0)))
            if np.isfinite(scale) and scale > 1e-6:
                return scale
        return 1.0


class LiveMappingViewer:
    """Live viser/nerfview display for streaming Gaussian mapping."""

    def __init__(
        self,
        port: int,
        device: str,
        max_gaussians: int,
        trajectory_stride: int,
        trajectory_scale: float,
        trajectory_color,
        radius_clip: float,
    ):
        self.device = torch.device(device)
        self.max_gaussians = max_gaussians
        self.trajectory_stride = max(1, trajectory_stride)
        self.trajectory_scale = trajectory_scale
        self.trajectory_color = tuple(trajectory_color)
        self.radius_clip = radius_clip
        self.lock = threading.Lock()
        self.splats: Optional[Dict[str, torch.Tensor]] = None
        self.sh_degree = 0
        self.camtoworlds = []
        self.num_frustums_added = 0

        self.server = viser.ViserServer(port=port, verbose=False)
        self.viewer = nerfview.Viewer(
            server=self.server,
            render_fn=self.render,
            mode="rendering",
        )
        print(f"Live mapping viewer: http://localhost:{port}")

    def _prepare_splats(self, splats_cpu: Dict[str, torch.Tensor]):
        num_gaussians = int(splats_cpu["means"].shape[0])
        if self.max_gaussians > 0 and num_gaussians > self.max_gaussians:
            opacities = torch.sigmoid(splats_cpu["opacities"].float())
            indices = torch.topk(opacities, k=self.max_gaussians).indices
        else:
            indices = torch.arange(num_gaussians)

        splats = {
            key: value[indices].to(self.device, non_blocking=True).detach()
            for key, value in splats_cpu.items()
        }
        colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
        sh_degree = int(np.sqrt(colors.shape[1]) - 1)
        return splats, sh_degree

    def update_gaussians(self, splats_cpu: Dict[str, torch.Tensor]):
        splats, sh_degree = self._prepare_splats(splats_cpu)
        with self.lock:
            self.splats = splats
            self.sh_degree = sh_degree
        print(
            "Live viewer updated Gaussians:",
            int(splats["means"].shape[0]),
            "shown /",
            int(splats_cpu["means"].shape[0]),
            "total",
        )

    def update_trajectory(self, camtoworlds: np.ndarray, Ks: np.ndarray, widths, heights):
        start = len(self.camtoworlds)
        for pose in camtoworlds:
            self.camtoworlds.append(pose.astype(np.float32))

        centers = np.stack([pose[:3, 3] for pose in self.camtoworlds]).astype(np.float32)
        if len(centers) >= 2:
            self.server.scene.add_spline_catmull_rom(
                "/live_vggt_trajectory/path",
                positions=centers,
                color=self.trajectory_color,
                line_width=4.0,
            )

        for local_idx, pose in enumerate(camtoworlds):
            global_idx = start + local_idx
            if global_idx % self.trajectory_stride != 0:
                continue

            T_world_camera = viser_tf.SE3.from_matrix(pose)
            K = Ks[local_idx]
            width = int(widths[local_idx])
            height = int(heights[local_idx])
            fy = max(float(K[1, 1]), 1e-6)
            fov = 2.0 * np.arctan2(height / 2.0, fy)
            aspect = width / max(height, 1)
            frame_name = f"/live_vggt_trajectory/camera_{global_idx:04d}"
            self.server.scene.add_frame(
                frame_name,
                wxyz=T_world_camera.rotation().wxyz,
                position=T_world_camera.translation(),
                axes_length=self.trajectory_scale,
                axes_radius=self.trajectory_scale * 0.04,
                origin_radius=self.trajectory_scale * 0.04,
            )
            self.server.scene.add_camera_frustum(
                f"{frame_name}/frustum",
                fov=fov,
                aspect=aspect,
                scale=self.trajectory_scale * 2.0,
                color=self.trajectory_color,
            )
            self.num_frustums_added += 1

        print(
            "Live viewer updated trajectory:",
            len(self.camtoworlds),
            "poses,",
            self.num_frustums_added,
            "frustums",
        )

    def update_trajectory_from_graph_state(self, graph_state: Dict):
        frames = []
        for submap in sorted(graph_state.get("submaps", []), key=lambda item: int(item["submap_id"])):
            submap_id = int(submap["submap_id"])
            for frame in submap.get("frames", []):
                frame_item = dict(frame)
                frame_item["submap_id"] = submap_id
                frames.append(frame_item)

        if not frames:
            return

        poses = [
            np.asarray(frame["T_world_camera"], dtype=np.float32)
            for frame in frames
        ]
        self.camtoworlds = poses
        centers = np.stack([pose[:3, 3] for pose in poses]).astype(np.float32)
        if len(centers) >= 2:
            self.server.scene.add_spline_catmull_rom(
                "/live_vggt_trajectory/path",
                positions=centers,
                color=self.trajectory_color,
                line_width=4.0,
            )

        frustum_count = 0
        for global_idx, (frame, pose) in enumerate(zip(frames, poses)):
            if global_idx % self.trajectory_stride != 0:
                continue

            T_world_camera = viser_tf.SE3.from_matrix(pose)
            K = np.asarray(frame["K"], dtype=np.float32)
            width = int(frame["width"])
            height = int(frame["height"])
            fy = max(float(K[1, 1]), 1e-6)
            fov = 2.0 * np.arctan2(height / 2.0, fy)
            aspect = width / max(height, 1)
            frame_name = (
                f"/live_vggt_trajectory/submap_{int(frame['submap_id']):06d}"
                f"/camera_{int(frame['frame_index']):03d}"
            )
            self.server.scene.add_frame(
                frame_name,
                wxyz=T_world_camera.rotation().wxyz,
                position=T_world_camera.translation(),
                axes_length=self.trajectory_scale,
                axes_radius=self.trajectory_scale * 0.04,
                origin_radius=self.trajectory_scale * 0.04,
            )
            self.server.scene.add_camera_frustum(
                f"{frame_name}/frustum",
                fov=fov,
                aspect=aspect,
                scale=self.trajectory_scale * 2.0,
                color=self.trajectory_color,
            )
            frustum_count += 1

        self.num_frustums_added = frustum_count
        print(
            "Live viewer synced trajectory from graph_state:",
            len(self.camtoworlds),
            "poses,",
            frustum_count,
            "frustums, loops=",
            graph_state.get("num_loops", 0),
        )

    @torch.no_grad()
    def render(self, camera_state: nerfview.CameraState, img_wh):
        width, height = img_wh
        with self.lock:
            splats = self.splats
            sh_degree = self.sh_degree

        if splats is None:
            return np.zeros((height, width, 3), dtype=np.float32)

        c2w = torch.from_numpy(camera_state.c2w).float().to(self.device)
        K = torch.from_numpy(camera_state.get_K(img_wh)).float().to(self.device)
        colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
        render_colors, _, _ = rasterization(
            means=splats["means"],
            quats=splats["quats"],
            scales=torch.exp(splats["scales"]),
            opacities=torch.sigmoid(splats["opacities"]),
            colors=colors,
            viewmats=torch.linalg.inv(c2w)[None],
            Ks=K[None],
            width=width,
            height=height,
            sh_degree=sh_degree,
            render_mode="RGB",
            packed=False,
            radius_clip=self.radius_clip,
        )
        return render_colors[0, ..., :3].detach().cpu().numpy()


def build_train_cfg(args):
    return SimpleNamespace(
        result_dir=args.result_dir,
        max_image_size=args.max_image_size,
        max_points_per_submap=args.max_points_per_submap,
        min_visible_frames=args.min_visible_frames,
        init_from_preview_frame=args.init_from_preview_frame,
        preview_frame=args.preview_frame,
        init_opacity=args.init_opacity,
        init_scale=args.init_scale,
        sh_degree=args.sh_degree,
        ssim_lambda=args.ssim_lambda,
        opacity_reg=args.opacity_reg,
        scale_reg=args.scale_reg,
        sh_reg=args.sh_reg,
        clamp_sh_value=args.clamp_sh_value,
        max_opacity=args.max_opacity,
        near_plane=args.near_plane,
        far_plane=args.far_plane,
        antialiased=args.antialiased,
        render_frozen=args.render_frozen,
        max_frozen_points=args.max_frozen_points,
        steps_per_submap=args.steps_per_submap,
        views_per_step=args.views_per_step,
        save_previews=args.save_previews,
        preview_with_frozen=args.preview_with_frozen,
        enable_densification=args.enable_densification,
        refine_start_iter=args.refine_start_iter,
        refine_stop_iter=args.refine_stop_iter,
        refine_every=args.refine_every,
        reset_every=args.reset_every,
        grow_grad2d=args.grow_grad2d,
        prune_opa=args.prune_opa,
        verbose_densification=args.verbose_densification,
        prune_after_train=args.prune_after_train,
        prune_min_opacity=args.prune_min_opacity,
        prune_max_scale_ratio=args.prune_max_scale_ratio,
        prune_min_scale=args.prune_min_scale,
        prune_max_sh_abs=args.prune_max_sh_abs,
        overlap_prune_after_train=args.overlap_prune_after_train,
        overlap_prune_radius=args.overlap_prune_radius,
        overlap_prune_radius_ratio=args.overlap_prune_radius_ratio,
        overlap_prune_min_opacity=args.overlap_prune_min_opacity,
        overlap_prune_max_scale_ratio=args.overlap_prune_max_scale_ratio,
        overlap_prune_opacity_margin=args.overlap_prune_opacity_margin,
        overlap_prune_max_old_points=args.overlap_prune_max_old_points,
        overlap_prune_close_only=args.overlap_prune_close_only,
        enable_pose_refine=args.enable_pose_refine,
        pose_refine_steps=args.pose_refine_steps,
        pose_refine_lr=args.pose_refine_lr,
        pose_refine_prior=args.pose_refine_prior,
        pose_refine_views_per_step=args.pose_refine_views_per_step,
        max_pose_refine_points=args.max_pose_refine_points,
        pose_refine_margin=args.pose_refine_margin,
        pose_refine_min_opacity=args.pose_refine_min_opacity,
        pose_refine_max_scale_percentile=args.pose_refine_max_scale_percentile,
        pose_refine_accept_worse=args.pose_refine_accept_worse,
    )


def write_outputs(result_dir, submap_states, args, graph_transforms=None):
    os.makedirs(os.path.join(result_dir, "submaps"), exist_ok=True)
    manifest = {
        "stream_dir": args.stream_dir,
        "num_submaps": len(submap_states),
        "submaps": [
            {
                "submap_id": int(item["submap_id"]),
                "source_bundle": item.get("source_bundle"),
                "frame_names": item["frame_names"],
                "num_gaussians": int(item["splats"]["means"].shape[0]),
                "splats_coord_frame": item.get("splats_coord_frame", "world"),
                "pose_refine": item.get("pose_refine"),
                "overlap_prune": item.get("overlap_prune"),
                "loop_overlap_prune": item.get("loop_overlap_prune"),
                "loop_finetune": item.get("loop_finetune"),
            }
            for item in submap_states
        ],
    }
    with open(os.path.join(result_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    if submap_states:
        global_splats = concat_submaps(submap_states, graph_transforms=graph_transforms)
        torch.save(
            {"step": args.steps_per_submap, "splats": global_splats},
            os.path.join(result_dir, "online_global_splats.pt"),
        )


def discover_bundles(stream_dir):
    if not os.path.isdir(stream_dir):
        return []
    names = [
        name
        for name in os.listdir(stream_dir)
        if name.startswith("submap_") and name.endswith(".npz")
    ]
    return [os.path.join(stream_dir, name) for name in sorted(names)]


def load_graph_state(stream_dir):
    path = os.path.join(stream_dir, "graph_state.json")
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except json.JSONDecodeError:
        return None


def graph_transforms_from_state(graph_state):
    if graph_state is None:
        return None
    transforms = {}
    for submap in graph_state.get("submaps", []):
        transforms[int(submap["submap_id"])] = torch.tensor(
            submap["T_world_submap"],
            dtype=torch.float32,
        )
    return transforms


def save_submap_states(result_dir, submap_states):
    os.makedirs(os.path.join(result_dir, "submaps"), exist_ok=True)
    for state in submap_states:
        torch.save(
            state,
            os.path.join(result_dir, "submaps", f"submap_{int(state['submap_id']):04d}.pt"),
        )


def graph_state_ready_for_states(graph_state, submap_states):
    if graph_state is None:
        return False
    graph_ids = {int(item["submap_id"]) for item in graph_state.get("submaps", [])}
    trained_ids = {int(state["submap_id"]) for state in submap_states}
    return graph_ids.issubset(trained_ids)


def submap_graph_lookup(graph_state):
    return {
        int(item["submap_id"]): item
        for item in graph_state.get("submaps", [])
    }


def state_transform(state, graph_transforms):
    submap_id = int(state["submap_id"])
    if graph_transforms is not None and submap_id in graph_transforms:
        return graph_transforms[submap_id]
    return state.get("T_world_submap", torch.eye(4))


def state_world_splats(state, graph_transforms):
    splats = state["splats"]
    if state.get("splats_coord_frame") == "submap_local":
        return transform_splats(splats, state_transform(state, graph_transforms))
    return splats


def estimate_world_scene_scale(submap_states, graph_transforms, max_points=200000):
    if not submap_states:
        return 1.0
    means = []
    for state in submap_states:
        world_splats = state_world_splats(state, graph_transforms)
        means.append(world_splats["means"].float())
    means = torch.cat(means, dim=0)
    if max_points > 0 and int(means.shape[0]) > max_points:
        indices = torch.randperm(int(means.shape[0]))[:max_points]
        means = means[indices]
    lo = torch.quantile(means, 0.05, dim=0)
    hi = torch.quantile(means, 0.95, dim=0)
    scale = float(torch.linalg.norm(hi - lo).item())
    return scale if np.isfinite(scale) and scale > 1e-6 else 1.0


def apply_keep_mask_to_state(state, keep):
    keep = keep.cpu().bool()
    num_before = int(state["splats"]["means"].shape[0])
    if int(keep.sum().item()) == 0:
        opacities = torch.sigmoid(state["splats"]["opacities"].float())
        keep[int(torch.argmax(opacities).item())] = True

    for key in list(state["splats"].keys()):
        state["splats"][key] = state["splats"][key][keep].detach().clone()

    point_indices = state.get("point_indices")
    if point_indices is not None and len(point_indices) == num_before:
        state["point_indices"] = np.asarray(point_indices)[keep.numpy()]

    return num_before - int(keep.sum().item())


def sample_old_overlap_index(old_means, old_opacities, old_state_pos, old_local_indices, max_points):
    num_old = int(old_means.shape[0])
    if max_points <= 0 or num_old <= max_points:
        indices = torch.arange(num_old)
    else:
        indices = torch.topk(old_opacities, k=max_points).indices

    return (
        old_means[indices],
        old_opacities[indices],
        old_state_pos[indices],
        old_local_indices[indices],
    )


def fuse_current_into_old(
    submap_states,
    current_state,
    current_world_splats,
    current_indices,
    old_sample_indices,
    sampled_old_means,
    sampled_old_opacities,
    sampled_old_state_pos,
    sampled_old_local_indices,
    graph_transforms,
    max_pairs,
):
    if max_pairs == 0 or len(current_indices) == 0:
        return 0

    if max_pairs > 0 and len(current_indices) > max_pairs:
        current_indices = current_indices[:max_pairs]
        old_sample_indices = old_sample_indices[:max_pairs]

    current_opacities = torch.sigmoid(current_state["splats"]["opacities"].float())
    fused = 0
    for current_idx_np, old_sample_idx_np in zip(current_indices, old_sample_indices):
        current_idx = int(current_idx_np)
        old_sample_idx = int(old_sample_idx_np)
        old_state_index = int(sampled_old_state_pos[old_sample_idx].item())
        old_local_idx = int(sampled_old_local_indices[old_sample_idx].item())
        old_state = submap_states[old_state_index]

        old_w = float(sampled_old_opacities[old_sample_idx].item())
        current_w = float(current_opacities[current_idx].item())
        denom = max(old_w + current_w, 1e-6)
        old_ratio = old_w / denom
        current_ratio = current_w / denom

        blended_world = (
            sampled_old_means[old_sample_idx] * old_ratio
            + current_world_splats["means"][current_idx] * current_ratio
        )
        T_old_world = torch.linalg.inv(state_transform(old_state, graph_transforms))
        blended_local = transform_splats(
            {"means": blended_world[None], "quats": old_state["splats"]["quats"][old_local_idx : old_local_idx + 1]},
            T_old_world,
        )["means"][0]

        old_state["splats"]["means"][old_local_idx] = blended_local.detach()
        for key in ["sh0", "shN", "scales"]:
            old_state["splats"][key][old_local_idx] = (
                old_state["splats"][key][old_local_idx] * old_ratio
                + current_state["splats"][key][current_idx] * current_ratio
            ).detach()
        old_state["splats"]["opacities"][old_local_idx] = torch.maximum(
            old_state["splats"]["opacities"][old_local_idx],
            current_state["splats"]["opacities"][current_idx],
        ).detach()
        fused += 1

    return fused


def loop_overlap_prune_and_fuse(submap_states, graph_transforms, args):
    if len(submap_states) < 2:
        return {"enabled": True, "removed": 0, "fused": 0, "reason": "not_enough_submaps"}

    scene_scale = estimate_world_scene_scale(
        submap_states,
        graph_transforms,
        max_points=args.loop_overlap_scene_sample_points,
    )
    radius = args.loop_overlap_prune_radius
    if radius <= 0.0:
        radius = args.loop_overlap_prune_radius_ratio * scene_scale
    if radius <= 0.0:
        return {"enabled": True, "removed": 0, "fused": 0, "reason": "non_positive_radius"}

    old_means = None
    old_opacities = None
    old_state_pos = None
    old_local_indices = None
    total_removed = 0
    total_fused = 0
    summaries = []

    for state_pos, state in enumerate(submap_states):
        world_splats = state_world_splats(state, graph_transforms)
        num_current = int(world_splats["means"].shape[0])
        keep = torch.ones(num_current, dtype=torch.bool)
        removed = 0
        fused = 0

        if old_means is not None and int(old_means.shape[0]) > 0 and num_current > 0:
            sampled = sample_old_overlap_index(
                old_means,
                old_opacities,
                old_state_pos,
                old_local_indices,
                args.loop_overlap_max_old_points,
            )
            sampled_old_means, sampled_old_opacities, sampled_old_state_pos, sampled_old_local_indices = sampled
            nearest = NearestNeighbors(n_neighbors=1, algorithm="auto")
            nearest.fit(sampled_old_means.numpy())
            distances, neighbor_indices = nearest.kneighbors(
                world_splats["means"].float().numpy(),
                return_distance=True,
            )
            distances = distances[:, 0]
            neighbor_indices = neighbor_indices[:, 0]

            current_opacities = torch.sigmoid(state["splats"]["opacities"].float()).numpy()
            current_scales_max = torch.exp(state["splats"]["scales"].float()).max(dim=-1).values.numpy()
            neighbor_opacities = sampled_old_opacities[torch.from_numpy(neighbor_indices).long()].numpy()

            close = distances < radius
            lower_or_equal_opacity = current_opacities <= (
                neighbor_opacities + args.loop_overlap_opacity_margin
            )
            low_quality = np.zeros_like(close, dtype=bool)
            if args.loop_overlap_min_opacity > 0.0:
                low_quality |= current_opacities < args.loop_overlap_min_opacity
            if args.loop_overlap_max_scale_ratio > 0.0:
                low_quality |= current_scales_max > args.loop_overlap_max_scale_ratio * scene_scale

            remove = close if args.loop_overlap_close_only else close & (lower_or_equal_opacity | low_quality)
            remove_indices = np.flatnonzero(remove)
            if args.loop_overlap_fuse:
                fused = fuse_current_into_old(
                    submap_states,
                    state,
                    world_splats,
                    remove_indices,
                    neighbor_indices[remove_indices],
                    sampled_old_means,
                    sampled_old_opacities,
                    sampled_old_state_pos,
                    sampled_old_local_indices,
                    graph_transforms,
                    args.loop_overlap_fuse_max_pairs,
                )

            keep = torch.from_numpy(~remove)
            removed = apply_keep_mask_to_state(state, keep)
            total_removed += removed
            total_fused += fused

        kept_world_splats = state_world_splats(state, graph_transforms)
        kept_count = int(kept_world_splats["means"].shape[0])
        if kept_count > 0:
            state_pos_tensor = torch.full((kept_count,), state_pos, dtype=torch.long)
            local_indices_tensor = torch.arange(kept_count, dtype=torch.long)
            opacities_tensor = torch.sigmoid(state["splats"]["opacities"].float())
            if old_means is None:
                old_means = kept_world_splats["means"].float()
                old_opacities = opacities_tensor
                old_state_pos = state_pos_tensor
                old_local_indices = local_indices_tensor
            else:
                old_means = torch.cat([old_means, kept_world_splats["means"].float()], dim=0)
                old_opacities = torch.cat([old_opacities, opacities_tensor], dim=0)
                old_state_pos = torch.cat([old_state_pos, state_pos_tensor], dim=0)
                old_local_indices = torch.cat([old_local_indices, local_indices_tensor], dim=0)

        summary = {
            "submap_id": int(state["submap_id"]),
            "num_after": int(state["splats"]["means"].shape[0]),
            "removed": int(removed),
            "fused": int(fused),
        }
        state.setdefault("loop_overlap_prune", []).append(summary)
        summaries.append(summary)

    return {
        "enabled": True,
        "removed": int(total_removed),
        "fused": int(total_fused),
        "radius": float(radius),
        "scene_scale": float(scene_scale),
        "submaps": summaries,
    }


def parameterize_splats(splats_cpu, device):
    return torch.nn.ParameterDict(
        {
            key: torch.nn.Parameter(value.detach().clone().to(device))
            for key, value in splats_cpu.items()
        }
    )


def local_scene_scale(splats_cpu):
    means = splats_cpu["means"].float()
    if int(means.shape[0]) < 2:
        return 1.0
    lo = torch.quantile(means, 0.05, dim=0)
    hi = torch.quantile(means, 0.95, dim=0)
    scale = float(torch.linalg.norm(hi - lo).item())
    return scale if np.isfinite(scale) and scale > 1e-6 else 1.0


def select_loop_finetune_states(submap_states, graph_state, args):
    graph_ids = {int(item["submap_id"]) for item in graph_state.get("submaps", [])}
    candidates = [state for state in submap_states if int(state["submap_id"]) in graph_ids]
    candidates = sorted(candidates, key=lambda item: int(item["submap_id"]))
    if args.loop_finetune_max_submaps > 0:
        candidates = candidates[-args.loop_finetune_max_submaps :]
    return candidates


def load_loop_finetune_frames(submap_info, T_world_submap, cfg, args, device):
    frames = submap_info.get("frames", [])
    if args.loop_finetune_frame_stride > 1:
        frames = frames[:: args.loop_finetune_frame_stride]
    if args.loop_finetune_max_frames > 0:
        frames = frames[: args.loop_finetune_max_frames]

    images = []
    Ks = []
    local_c2ws = []
    widths = []
    heights = []
    T_submap_world = torch.linalg.inv(T_world_submap.to(device))

    for frame in frames:
        image_path = frame.get("image_path")
        if not image_path or not os.path.exists(image_path):
            continue
        image, K, width, height = load_image(
            image_path,
            np.asarray(frame["K"], dtype=np.float32),
            cfg.max_image_size,
            device,
        )
        T_world_camera = torch.tensor(
            frame["T_world_camera"],
            dtype=torch.float32,
            device=device,
        )
        images.append(image)
        Ks.append(K)
        local_c2ws.append(T_submap_world @ T_world_camera)
        widths.append(width)
        heights.append(height)

    return images, Ks, local_c2ws, widths, heights


def build_local_frozen_map(target_state, submap_states, graph_transforms, args, device):
    if not args.loop_finetune_render_frozen:
        return None

    other_states = [
        state
        for state in submap_states
        if int(state["submap_id"]) != int(target_state["submap_id"])
    ]
    if not other_states:
        return None

    world_splats = concat_submaps(other_states, graph_transforms=graph_transforms)
    T_submap_world = torch.linalg.inv(state_transform(target_state, graph_transforms))
    local_frozen = transform_splats(world_splats, T_submap_world)
    return sample_splats_to_device(
        local_frozen,
        args.loop_finetune_max_frozen_points,
        device,
    )


def fine_tune_one_loop_submap(state, submap_info, graph_transforms, submap_states, cfg, args, device):
    submap_id = int(state["submap_id"])
    T_world_submap = state_transform(state, graph_transforms).float()
    images, Ks, local_c2ws, widths, heights = load_loop_finetune_frames(
        submap_info,
        T_world_submap,
        cfg,
        args,
        device,
    )
    if not images:
        return {
            "submap_id": submap_id,
            "enabled": True,
            "updated": False,
            "reason": "no_images",
        }

    splats = parameterize_splats(state["splats"], device)
    scene_scale = local_scene_scale(state["splats"])
    optimizers = make_optimizers(splats, scene_scale)
    for optimizer in optimizers.values():
        for group in optimizer.param_groups:
            group["lr"] *= args.loop_finetune_lr_scale

    frozen_splats = build_local_frozen_map(
        state,
        submap_states,
        graph_transforms,
        args,
        device,
    )

    before_loss = None
    after_loss = None
    views_per_step = max(1, min(args.loop_finetune_views_per_step, len(images)))
    pbar = tqdm.tqdm(
        range(args.loop_finetune_steps),
        desc=f"loop fine-tune {submap_id:04d}",
        leave=False,
    )
    for step in pbar:
        render_splats = merge_for_render(splats, frozen_splats)
        local_indices = np.random.choice(
            len(images),
            size=views_per_step,
            replace=False,
        )
        total_loss = 0.0
        for local_idx in local_indices:
            render, _ = rasterize_current(
                render_splats,
                local_c2ws[local_idx],
                Ks[local_idx],
                widths[local_idx],
                heights[local_idx],
                cfg.sh_degree,
                cfg.antialiased,
                cfg.near_plane,
                cfg.far_plane,
            )
            total_loss = total_loss + reconstruction_loss(
                render,
                images[local_idx],
                cfg.ssim_lambda,
            )

        render_loss = total_loss / len(local_indices)
        if step == 0:
            before_loss = float(render_loss.detach().cpu())
        loss = render_loss + regularization_loss(splats, cfg)
        loss.backward()
        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        clamp_splats_(splats, cfg)
        after_loss = float(render_loss.detach().cpu())
        pbar.set_postfix(loss=f"{after_loss:.4f}")

    state["splats"] = splats_to_cpu(splats)
    summary = {
        "submap_id": submap_id,
        "enabled": True,
        "updated": True,
        "steps": int(args.loop_finetune_steps),
        "num_frames": int(len(images)),
        "before_loss": before_loss,
        "after_loss": after_loss,
        "used_frozen": frozen_splats is not None,
    }
    state.setdefault("loop_finetune", []).append(summary)
    return summary


def loop_local_finetune(submap_states, graph_state, graph_transforms, cfg, args, device):
    if not submap_states:
        return {"enabled": True, "updated": 0, "reason": "no_submaps"}
    lookup = submap_graph_lookup(graph_state)
    candidates = select_loop_finetune_states(submap_states, graph_state, args)
    summaries = []
    for state in candidates:
        submap_info = lookup.get(int(state["submap_id"]))
        if submap_info is None:
            continue
        summaries.append(
            fine_tune_one_loop_submap(
                state,
                submap_info,
                graph_transforms,
                submap_states,
                cfg,
                args,
                device,
            )
        )

    updated = sum(1 for item in summaries if item.get("updated"))
    return {
        "enabled": True,
        "updated": int(updated),
        "submaps": summaries,
    }


def run_loop_postprocess_if_ready(
    submap_states,
    graph_state,
    graph_transforms,
    cfg,
    args,
    device,
):
    if not graph_state_ready_for_states(graph_state, submap_states):
        return False, {
            "ran": False,
            "reason": "waiting_for_all_graph_submaps",
        }

    output = {
        "ran": True,
        "num_loops": int(graph_state.get("num_loops", 0)),
    }
    if args.enable_loop_overlap_prune:
        output["overlap_prune"] = loop_overlap_prune_and_fuse(
            submap_states,
            graph_transforms,
            args,
        )
    if args.enable_loop_finetune and args.loop_finetune_steps > 0:
        output["local_finetune"] = loop_local_finetune(
            submap_states,
            graph_state,
            graph_transforms,
            cfg,
            args,
            device,
        )
    return True, output


def parse_args():
    parser = argparse.ArgumentParser(description="Consume VGGT-SLAM submap bundles while they are produced.")
    parser.add_argument("--stream_dir", required=True)
    parser.add_argument("--result_dir", default="results/streaming_keyframe_map")
    parser.add_argument("--poll_interval", type=float, default=1.0)
    parser.add_argument("--stop_when_done", action="store_true")
    parser.add_argument("--enable_live_viewer", action="store_true", help="Show the growing VGGT trajectory and Gaussian map in one live viser viewer")
    parser.add_argument("--viewer_port", type=int, default=8081)
    parser.add_argument("--viewer_max_gaussians", type=int, default=200000, help="Maximum high-opacity Gaussians shown in the live viewer. 0 shows all.")
    parser.add_argument("--viewer_trajectory_stride", type=int, default=5)
    parser.add_argument("--viewer_trajectory_scale", type=float, default=0.05)
    parser.add_argument("--viewer_trajectory_color", type=int, nargs=3, default=[255, 80, 40])
    parser.add_argument("--viewer_radius_clip", type=float, default=3.0)
    parser.add_argument("--keep_viewer_open", action="store_true", help="Keep the live viewer running after the producer writes done.json")

    parser.add_argument("--steps_per_submap", type=int, default=300)
    parser.add_argument("--views_per_step", type=int, default=1)
    parser.add_argument("--max_points_per_submap", type=int, default=15000)
    parser.add_argument("--min_visible_frames", type=int, default=1)
    parser.add_argument("--init_from_preview_frame", action="store_true")
    parser.add_argument("--render_frozen", action="store_true")
    parser.add_argument("--max_frozen_points", type=int, default=30000)
    parser.add_argument("--max_image_size", type=int, default=640)
    parser.add_argument("--sh_degree", type=int, default=0)
    parser.add_argument("--ssim_lambda", type=float, default=0.0)
    parser.add_argument("--opacity_reg", type=float, default=0.0)
    parser.add_argument("--scale_reg", type=float, default=0.0)
    parser.add_argument("--sh_reg", type=float, default=0.0)
    parser.add_argument("--clamp_sh_value", type=float, default=0.0)
    parser.add_argument("--max_opacity", type=float, default=1.0)
    parser.add_argument("--init_opacity", type=float, default=0.1)
    parser.add_argument("--init_scale", type=float, default=1.0)
    parser.add_argument("--near_plane", type=float, default=0.01)
    parser.add_argument("--far_plane", type=float, default=1e10)
    parser.add_argument("--antialiased", action="store_true")

    parser.add_argument("--enable_pose_refine", action="store_true")
    parser.add_argument("--pose_refine_steps", type=int, default=50)
    parser.add_argument("--pose_refine_lr", type=float, default=1e-4)
    parser.add_argument("--pose_refine_prior", type=float, default=1e-2)
    parser.add_argument("--pose_refine_views_per_step", type=int, default=1)
    parser.add_argument("--max_pose_refine_points", type=int, default=80000)
    parser.add_argument("--pose_refine_margin", type=float, default=64.0)
    parser.add_argument("--pose_refine_min_opacity", type=float, default=0.03)
    parser.add_argument("--pose_refine_max_scale_percentile", type=float, default=75.0)
    parser.add_argument("--pose_refine_accept_worse", action="store_true")

    parser.add_argument("--enable_densification", action="store_true")
    parser.add_argument("--refine_start_iter", type=int, default=50)
    parser.add_argument("--refine_stop_iter", type=int, default=300)
    parser.add_argument("--refine_every", type=int, default=50)
    parser.add_argument("--reset_every", type=int, default=1000000)
    parser.add_argument("--grow_grad2d", type=float, default=0.0002)
    parser.add_argument("--prune_opa", type=float, default=0.005)
    parser.add_argument("--prune_after_train", action="store_true")
    parser.add_argument("--prune_min_opacity", type=float, default=0.0)
    parser.add_argument("--prune_max_scale_ratio", type=float, default=0.0)
    parser.add_argument("--prune_min_scale", type=float, default=0.0)
    parser.add_argument("--prune_max_sh_abs", type=float, default=0.0)
    parser.add_argument("--overlap_prune_after_train", action="store_true")
    parser.add_argument("--overlap_prune_radius", type=float, default=0.0)
    parser.add_argument("--overlap_prune_radius_ratio", type=float, default=0.003)
    parser.add_argument("--overlap_prune_min_opacity", type=float, default=0.03)
    parser.add_argument("--overlap_prune_max_scale_ratio", type=float, default=0.03)
    parser.add_argument("--overlap_prune_opacity_margin", type=float, default=0.0)
    parser.add_argument("--overlap_prune_max_old_points", type=int, default=200000)
    parser.add_argument("--overlap_prune_close_only", action="store_true")
    parser.add_argument("--verbose_densification", action="store_true")

    parser.add_argument("--enable_loop_overlap_prune", action="store_true", help="After a loop closure, prune duplicate Gaussians between transformed submaps")
    parser.add_argument("--loop_overlap_prune_radius", type=float, default=0.0)
    parser.add_argument("--loop_overlap_prune_radius_ratio", type=float, default=0.003)
    parser.add_argument("--loop_overlap_min_opacity", type=float, default=0.03)
    parser.add_argument("--loop_overlap_max_scale_ratio", type=float, default=0.03)
    parser.add_argument("--loop_overlap_opacity_margin", type=float, default=0.0)
    parser.add_argument("--loop_overlap_max_old_points", type=int, default=200000)
    parser.add_argument("--loop_overlap_scene_sample_points", type=int, default=200000)
    parser.add_argument("--loop_overlap_close_only", action="store_true")
    parser.add_argument("--loop_overlap_fuse", action="store_true", help="Blend duplicate current Gaussians into older kept Gaussians before pruning them")
    parser.add_argument("--loop_overlap_fuse_max_pairs", type=int, default=20000)

    parser.add_argument("--enable_loop_finetune", action="store_true", help="After a loop closure, lightly fine-tune local Gaussian submaps with updated graph poses")
    parser.add_argument("--loop_finetune_steps", type=int, default=80)
    parser.add_argument("--loop_finetune_lr_scale", type=float, default=0.25)
    parser.add_argument("--loop_finetune_views_per_step", type=int, default=1)
    parser.add_argument("--loop_finetune_max_submaps", type=int, default=4, help="Fine-tune the latest N graph submaps after a loop closure. 0 means all.")
    parser.add_argument("--loop_finetune_max_frames", type=int, default=4)
    parser.add_argument("--loop_finetune_frame_stride", type=int, default=1)
    parser.add_argument("--loop_finetune_render_frozen", action="store_true")
    parser.add_argument("--loop_finetune_max_frozen_points", type=int, default=50000)

    parser.add_argument("--save_previews", action="store_true")
    parser.add_argument("--preview_with_frozen", action="store_true")
    parser.add_argument("--preview_frame", choices=["first", "middle", "last"], default="middle")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    set_random_seed(args.seed)
    os.makedirs(args.result_dir, exist_ok=True)
    os.makedirs(os.path.join(args.result_dir, "submaps"), exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = build_train_cfg(args)
    processed = set()
    submap_states = []
    graph_state = None
    graph_transforms = None
    last_graph_version = None
    last_loop_postprocess_num = 0
    pending_loop_postprocess = False
    live_viewer = None
    if args.enable_live_viewer:
        live_viewer = LiveMappingViewer(
            port=args.viewer_port,
            device=device,
            max_gaussians=args.viewer_max_gaussians,
            trajectory_stride=args.viewer_trajectory_stride,
            trajectory_scale=args.viewer_trajectory_scale,
            trajectory_color=args.viewer_trajectory_color,
            radius_clip=args.viewer_radius_clip,
        )

    print(f"Watching stream directory: {args.stream_dir}")
    while True:
        latest_graph_state = load_graph_state(args.stream_dir)
        latest_graph_version = (
            latest_graph_state.get("version") if latest_graph_state is not None else None
        )
        if latest_graph_state is not None and latest_graph_version != last_graph_version:
            graph_state = latest_graph_state
            graph_transforms = graph_transforms_from_state(graph_state)
            last_graph_version = latest_graph_version
            current_num_loops = int(graph_state.get("num_loops", 0))
            if current_num_loops > last_loop_postprocess_num:
                pending_loop_postprocess = True
            if live_viewer is not None:
                live_viewer.update_trajectory_from_graph_state(graph_state)
                if submap_states:
                    live_viewer.update_gaussians(
                        concat_submaps(submap_states, graph_transforms=graph_transforms)
                    )
            if submap_states:
                write_outputs(args.result_dir, submap_states, args, graph_transforms)

        new_bundle_paths = [path for path in discover_bundles(args.stream_dir) if path not in processed]
        for bundle_path in new_bundle_paths:
            parser = BundleParser(bundle_path)
            if live_viewer is not None and graph_state is None:
                live_viewer.update_trajectory(
                    parser.camtoworlds,
                    parser.Ks,
                    parser.widths,
                    parser.heights,
                )

            frozen_splats_cpu = (
                concat_submaps(submap_states, graph_transforms=graph_transforms)
                if submap_states
                else None
            )
            state = train_submap(
                parser.submap_id,
                list(range(len(parser.image_paths))),
                parser,
                cfg,
                device,
                frozen_splats_cpu=frozen_splats_cpu,
            )
            state["source_bundle"] = bundle_path
            submap_states.append(state)
            torch.save(
                state,
                os.path.join(args.result_dir, "submaps", f"submap_{parser.submap_id:04d}.pt"),
            )
            write_outputs(args.result_dir, submap_states, args, graph_transforms)
            if live_viewer is not None:
                live_viewer.update_gaussians(
                    concat_submaps(submap_states, graph_transforms=graph_transforms)
                )

            processed.add(bundle_path)
            print(f"Consumed {bundle_path}")

        if pending_loop_postprocess and graph_state is not None and submap_states:
            did_run, loop_postprocess_summary = run_loop_postprocess_if_ready(
                submap_states,
                graph_state,
                graph_transforms,
                cfg,
                args,
                device,
            )
            if did_run:
                print("Loop postprocess:", json.dumps(loop_postprocess_summary, indent=2))
                save_submap_states(args.result_dir, submap_states)
                write_outputs(args.result_dir, submap_states, args, graph_transforms)
                if live_viewer is not None:
                    live_viewer.update_gaussians(
                        concat_submaps(submap_states, graph_transforms=graph_transforms)
                    )
                last_loop_postprocess_num = int(graph_state.get("num_loops", 0))
                pending_loop_postprocess = False

        done_path = os.path.join(args.stream_dir, "done.json")
        if args.stop_when_done and os.path.exists(done_path):
            remaining = [path for path in discover_bundles(args.stream_dir) if path not in processed]
            if not remaining:
                print("Producer marked stream done. Exiting.")
                if live_viewer is not None and args.keep_viewer_open:
                    print("Keeping live viewer open. Press Ctrl+C to exit.")
                    while True:
                        time.sleep(100000)
                break

        time.sleep(args.poll_interval)


if __name__ == "__main__":
    main()
