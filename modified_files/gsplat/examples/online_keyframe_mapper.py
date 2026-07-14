import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
import tqdm

from datasets.colmap import Parser
from fused_ssim import fused_ssim
from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy
from scipy.spatial.transform import Rotation as SciPyRotation
from sklearn.neighbors import NearestNeighbors
from utils import CameraOptModule, knn, rgb_to_sh, set_random_seed


def load_image(path: str, K: np.ndarray, max_image_size: int, device: str):
    image = imageio.imread(path)[..., :3]
    height, width = image.shape[:2]
    K = K.copy()

    if max_image_size > 0 and max(height, width) > max_image_size:
        scale = max_image_size / max(height, width)
        new_height = max(1, int(round(height * scale)))
        new_width = max(1, int(round(width * scale)))
    else:
        new_height, new_width = height, width

    image_t = torch.from_numpy(image).float().to(device) / 255.0
    if (new_height, new_width) != (height, width):
        image_t = image_t.permute(2, 0, 1).unsqueeze(0)
        image_t = F.interpolate(image_t, size=(new_height, new_width), mode="area")
        image_t = image_t.squeeze(0).permute(1, 2, 0)
        K[0, :] *= new_width / width
        K[1, :] *= new_height / height

    return image_t, torch.from_numpy(K).float().to(device), new_width, new_height


def submap_ranges(num_images: int, submap_size: int, overlap: int):
    step = max(1, submap_size - overlap)
    start = 0
    while start < num_images:
        end = min(num_images, start + submap_size)
        yield list(range(start, end))
        if end == num_images:
            break
        start += step


def rotation_angle_deg(R_delta: np.ndarray):
    trace = np.trace(R_delta)
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)))


def select_keyframe_indices(
    camtoworlds: np.ndarray,
    dynamic: bool,
    min_translation: float,
    min_rotation_deg: float,
    max_interval: int,
):
    if not dynamic:
        return list(range(len(camtoworlds)))

    keyframes = [0]
    last_idx = 0
    for idx in range(1, len(camtoworlds)):
        t_delta = np.linalg.norm(camtoworlds[idx, :3, 3] - camtoworlds[last_idx, :3, 3])
        R_delta = camtoworlds[idx, :3, :3] @ camtoworlds[last_idx, :3, :3].T
        r_delta = rotation_angle_deg(R_delta)
        interval = idx - last_idx
        if (
            t_delta >= min_translation
            or r_delta >= min_rotation_deg
            or (max_interval > 0 and interval >= max_interval)
        ):
            keyframes.append(idx)
            last_idx = idx

    if keyframes[-1] != len(camtoworlds) - 1:
        keyframes.append(len(camtoworlds) - 1)
    return keyframes


def select_visible_points(
    points: np.ndarray,
    rgbs: np.ndarray,
    camtoworlds: List[np.ndarray],
    Ks: List[np.ndarray],
    widths: List[int],
    heights: List[int],
    max_points: int,
    near: float,
    min_visible_frames: int = 1,
    reference_view: Optional[int] = None,
):
    visible_count = np.zeros((len(points),), dtype=np.int32)
    reference_visible = np.ones((len(points),), dtype=bool)

    for view_idx, (camtoworld, K, width, height) in enumerate(zip(camtoworlds, Ks, widths, heights)):
        worldtocam = np.linalg.inv(camtoworld)
        R = worldtocam[:3, :3]
        t = worldtocam[:3, 3]
        points_cam = points @ R.T + t
        z = points_cam[:, 2]
        valid_z = z > near
        x = K[0, 0] * points_cam[:, 0] / np.maximum(z, near) + K[0, 2]
        y = K[1, 1] * points_cam[:, 1] / np.maximum(z, near) + K[1, 2]
        visible = valid_z & (x >= 0) & (x < width) & (y >= 0) & (y < height)
        visible_count += visible.astype(np.int32)
        if reference_view is not None and view_idx == reference_view:
            reference_visible = visible

    indices = np.flatnonzero((visible_count >= min_visible_frames) & reference_visible)
    if len(indices) == 0:
        indices = np.flatnonzero((visible_count > 0) & reference_visible)
    if len(indices) == 0:
        indices = np.arange(len(points))

    if max_points > 0 and len(indices) > max_points:
        weights = visible_count[indices]
        order = np.argsort(-weights, kind="stable")
        indices = indices[order[:max_points]]

    return points[indices], rgbs[indices], indices


def init_splats(
    points_np: np.ndarray,
    rgbs_np: np.ndarray,
    init_opacity: float,
    init_scale: float,
    sh_degree: int,
    device: str,
):
    points = torch.from_numpy(points_np).float().to(device)
    rgbs = torch.from_numpy(rgbs_np / 255.0).float().to(device)

    with torch.no_grad():
        if points.shape[0] >= 2:
            num_neighbors = min(4, points.shape[0])
            dist2_avg = (knn(points, num_neighbors)[:, 1:] ** 2).mean(dim=-1)
            dist_avg = torch.sqrt(torch.clamp(dist2_avg, min=1e-8))
        else:
            dist_avg = torch.full((points.shape[0],), 1e-3, device=device)
        scales = torch.log(dist_avg * init_scale).unsqueeze(-1).repeat(1, 3)

    num_points = points.shape[0]
    colors = torch.zeros((num_points, (sh_degree + 1) ** 2, 3), device=device)
    colors[:, 0, :] = rgb_to_sh(rgbs)

    splats = torch.nn.ParameterDict(
        {
            "means": torch.nn.Parameter(points),
            "scales": torch.nn.Parameter(scales),
            "quats": torch.nn.Parameter(torch.rand((num_points, 4), device=device)),
            "opacities": torch.nn.Parameter(
                torch.logit(torch.full((num_points,), init_opacity, device=device))
            ),
            "sh0": torch.nn.Parameter(colors[:, :1, :]),
            "shN": torch.nn.Parameter(colors[:, 1:, :]),
        }
    )
    return splats


def make_optimizers(splats: torch.nn.ParameterDict, scene_scale: float):
    lrs = {
        "means": 1.6e-4 * scene_scale,
        "scales": 5e-3,
        "quats": 1e-3,
        "opacities": 5e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20,
    }
    return {
        name: torch.optim.Adam([{"params": param, "lr": lrs[name], "name": name}], eps=1e-15)
        for name, param in splats.items()
    }


def splats_to_cpu(splats: torch.nn.ParameterDict):
    return {name: param.detach().cpu() for name, param in splats.items()}


def quat_multiply_wxyz(q1: torch.Tensor, q2: torch.Tensor):
    """Hamilton product for quaternions in gsplat's wxyz convention."""
    w1, x1, y1, z1 = torch.unbind(q1, dim=-1)
    w2, x2, y2, z2 = torch.unbind(q2, dim=-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def rotmat_to_quat_wxyz(R: torch.Tensor):
    quat_xyzw = SciPyRotation.from_matrix(R.detach().cpu().numpy()).as_quat()
    quat_wxyz = np.array(
        [quat_xyzw[3], quat_xyzw[0], quat_xyzw[1], quat_xyzw[2]],
        dtype=np.float32,
    )
    return torch.from_numpy(quat_wxyz).to(device=R.device, dtype=R.dtype)


def as_transform_tensor(transform, dtype=torch.float32, device="cpu"):
    if torch.is_tensor(transform):
        return transform.detach().to(device=device, dtype=dtype)
    return torch.tensor(transform, dtype=dtype, device=device)


def transform_splats(
    splats_cpu: Dict[str, torch.Tensor],
    transform,
):
    """
    Apply an SE(3)-style transform to a splat dictionary. Means and rotations
    move with the transform; colors, opacity, and log-scales are copied.
    """
    means = splats_cpu["means"].float()
    T = as_transform_tensor(transform, dtype=means.dtype, device=means.device)
    R = T[:3, :3]
    t = T[:3, 3]

    transformed = {}
    for key, value in splats_cpu.items():
        transformed[key] = value.detach().clone()

    transformed["means"] = means @ R.T + t
    quat_transform = rotmat_to_quat_wxyz(R)
    quats = F.normalize(splats_cpu["quats"].float(), dim=-1)
    transformed["quats"] = quat_multiply_wxyz(
        quat_transform.expand_as(quats),
        quats,
    )
    return transformed


def get_state_world_transform(state: Dict, graph_transforms: Optional[Dict[int, torch.Tensor]] = None):
    submap_id = int(state["submap_id"])
    if graph_transforms is not None and submap_id in graph_transforms:
        return graph_transforms[submap_id]
    return state.get("T_world_submap", torch.eye(4))


def sample_splats_to_device(
    splats_cpu: Optional[Dict[str, torch.Tensor]],
    max_points: int,
    device: str,
):
    if splats_cpu is None:
        return None

    num_points = int(splats_cpu["means"].shape[0])
    if num_points == 0:
        return None

    if max_points > 0 and num_points > max_points:
        indices = torch.from_numpy(
            np.random.choice(num_points, size=max_points, replace=False)
        ).long()
    else:
        indices = torch.arange(num_points).long()

    return {
        key: value[indices].to(device, non_blocking=True).detach()
        for key, value in splats_cpu.items()
    }


def sample_visible_splats_to_device(
    splats_cpu: Optional[Dict[str, torch.Tensor]],
    camtoworlds: List[torch.Tensor],
    Ks: List[torch.Tensor],
    widths: List[int],
    heights: List[int],
    max_points: int,
    near: float,
    margin: float,
    min_opacity: float,
    max_scale_percentile: float,
    device: str,
):
    if splats_cpu is None:
        return None, {
            "num_total": 0,
            "num_visible": 0,
            "num_quality": 0,
            "num_used": 0,
        }

    num_points = int(splats_cpu["means"].shape[0])
    if num_points == 0:
        return None, {
            "num_total": 0,
            "num_visible": 0,
            "num_quality": 0,
            "num_used": 0,
        }

    means = splats_cpu["means"].float()
    visible_count = torch.zeros(num_points, dtype=torch.int16)
    quality = torch.isfinite(means).all(dim=-1)

    for camtoworld, K, width, height in zip(camtoworlds, Ks, widths, heights):
        worldtocam = torch.linalg.inv(camtoworld.detach().cpu())
        R = worldtocam[:3, :3]
        t = worldtocam[:3, 3]
        points_cam = means @ R.T + t
        z = points_cam[:, 2]
        K_cpu = K.detach().cpu()
        x = K_cpu[0, 0] * points_cam[:, 0] / torch.clamp(z, min=near) + K_cpu[0, 2]
        y = K_cpu[1, 1] * points_cam[:, 1] / torch.clamp(z, min=near) + K_cpu[1, 2]
        visible = (
            (z > near)
            & (x >= -margin)
            & (x < width + margin)
            & (y >= -margin)
            & (y < height + margin)
        )
        visible_count += visible.to(torch.int16)

    if min_opacity > 0.0:
        opacities = splats_cpu["opacities"].float()
        quality &= torch.isfinite(opacities)
        quality &= torch.sigmoid(opacities) >= min_opacity

    scales_max = None
    if max_scale_percentile > 0.0:
        scales_max = torch.exp(splats_cpu["scales"].float()).max(dim=-1).values
        quality &= torch.isfinite(scales_max)

    visible_mask = visible_count > 0
    candidate_mask = visible_mask & quality
    indices = torch.nonzero(candidate_mask, as_tuple=False).squeeze(-1)
    if int(indices.numel()) == 0:
        indices = torch.nonzero(visible_mask, as_tuple=False).squeeze(-1)
    if int(indices.numel()) == 0:
        return None, {
            "num_total": num_points,
            "num_visible": 0,
            "num_quality": int(quality.sum().item()),
            "num_used": 0,
        }

    if scales_max is not None and int(indices.numel()) > 1:
        percentile = min(max(max_scale_percentile, 0.0), 100.0) / 100.0
        scale_limit = torch.quantile(scales_max[indices], percentile)
        indices = indices[scales_max[indices] <= scale_limit]

    if max_points > 0 and int(indices.numel()) > max_points:
        _, topk = torch.topk(visible_count[indices].float(), k=max_points)
        indices = indices[topk]

    splats = {
        key: value[indices].to(device, non_blocking=True).detach()
        for key, value in splats_cpu.items()
    }
    return splats, {
        "num_total": num_points,
        "num_visible": int(visible_mask.sum().item()),
        "num_quality": int(quality.sum().item()),
        "num_used": int(indices.numel()),
    }


def merge_for_render(
    current_splats: torch.nn.ParameterDict,
    frozen_splats: Optional[Dict[str, torch.Tensor]],
):
    if frozen_splats is None:
        return current_splats

    merged = {}
    for key, value in current_splats.items():
        merged[key] = torch.cat([value, frozen_splats[key]], dim=0)
    return merged


def retain_strategy_grad(info: Dict, key_for_gradient: str):
    value = info[key_for_gradient]
    value.retain_grad()


def slice_strategy_info(info: Dict, num_current: int, key_for_gradient: str):
    sliced = dict(info)
    for key in [key_for_gradient, "radii"]:
        value = sliced.get(key)
        if torch.is_tensor(value) and value.ndim >= 2 and value.shape[1] >= num_current:
            current_value = value[:, :num_current].detach().contiguous()
            if key == key_for_gradient:
                if value.grad is None:
                    raise RuntimeError(
                        f"{key_for_gradient}.grad is None. Call retain_strategy_grad() before backward."
                    )
                current_value.grad = value.grad[:, :num_current].contiguous()
            sliced[key] = current_value
    return sliced


def rasterize_current(
    splats: Dict[str, torch.Tensor],
    camtoworld: torch.Tensor,
    K: torch.Tensor,
    width: int,
    height: int,
    sh_degree: int,
    antialiased: bool,
    near_plane: float,
    far_plane: float,
    return_info: bool = False,
):
    colors = torch.cat([splats["sh0"], splats["shN"]], dim=1)
    renders, alphas, info = rasterization(
        means=splats["means"],
        quats=splats["quats"],
        scales=torch.exp(splats["scales"]),
        opacities=torch.sigmoid(splats["opacities"]),
        colors=colors,
        viewmats=torch.linalg.inv(camtoworld[None]),
        Ks=K[None],
        width=width,
        height=height,
        packed=False,
        rasterize_mode="antialiased" if antialiased else "classic",
        sh_degree=sh_degree,
        near_plane=near_plane,
        far_plane=far_plane,
        render_mode="RGB",
    )
    if return_info:
        return renders[0], alphas[0], info
    return renders[0], alphas[0]


@torch.no_grad()
def save_preview(
    output_dir: str,
    submap_id: int,
    splats: Dict[str, torch.Tensor],
    target: torch.Tensor,
    camtoworld: torch.Tensor,
    K: torch.Tensor,
    width: int,
    height: int,
    cfg,
):
    os.makedirs(output_dir, exist_ok=True)
    render, _ = rasterize_current(
        splats,
        camtoworld,
        K,
        width,
        height,
        cfg.sh_degree,
        cfg.antialiased,
        cfg.near_plane,
        cfg.far_plane,
    )
    canvas = torch.cat([target, torch.clamp(render, 0.0, 1.0)], dim=1)
    imageio.imwrite(
        os.path.join(output_dir, f"submap_{submap_id:04d}.png"),
        (canvas.detach().cpu().numpy() * 255).astype(np.uint8),
    )


def reconstruction_loss(render: torch.Tensor, target: torch.Tensor, ssim_lambda: float):
    l1 = F.l1_loss(render, target)
    if ssim_lambda <= 0.0:
        return l1

    render_bchw = render.permute(2, 0, 1).unsqueeze(0)
    target_bchw = target.permute(2, 0, 1).unsqueeze(0)
    ssim_loss = 1.0 - fused_ssim(render_bchw, target_bchw, padding="valid")
    return l1 * (1.0 - ssim_lambda) + ssim_loss * ssim_lambda


@torch.no_grad()
def evaluate_pose_refine_loss(
    splats: Dict[str, torch.Tensor],
    images: List[torch.Tensor],
    Ks: List[torch.Tensor],
    camtoworlds: List[torch.Tensor],
    widths: List[int],
    heights: List[int],
    cfg,
):
    losses = []
    for image, K, camtoworld, width, height in zip(images, Ks, camtoworlds, widths, heights):
        render, _ = rasterize_current(
            splats,
            camtoworld,
            K,
            width,
            height,
            cfg.sh_degree,
            cfg.antialiased,
            cfg.near_plane,
            cfg.far_plane,
        )
        losses.append(reconstruction_loss(render, image, cfg.ssim_lambda))
    return float(torch.stack(losses).mean().cpu())


def refine_submap_poses(
    submap_id: int,
    frame_images: List[torch.Tensor],
    frame_Ks: List[torch.Tensor],
    frame_c2ws: List[torch.Tensor],
    frame_widths: List[int],
    frame_heights: List[int],
    frozen_splats: Optional[Dict[str, torch.Tensor]],
    cfg,
    device: str,
):
    if frozen_splats is None or cfg.pose_refine_steps <= 0:
        return frame_c2ws, {
            "enabled": bool(cfg.enable_pose_refine),
            "accepted": False,
            "reason": "no_frozen_map",
        }

    num_frames = len(frame_c2ws)
    c2ws_init = torch.stack(frame_c2ws).detach()
    before_loss = evaluate_pose_refine_loss(
        frozen_splats,
        frame_images,
        frame_Ks,
        frame_c2ws,
        frame_widths,
        frame_heights,
        cfg,
    )

    pose_adjust = CameraOptModule(num_frames).to(device)
    pose_adjust.zero_init()
    optimizer = torch.optim.Adam(pose_adjust.parameters(), lr=cfg.pose_refine_lr)
    all_ids = torch.arange(num_frames, dtype=torch.long, device=device)

    pbar = tqdm.tqdm(
        range(cfg.pose_refine_steps),
        desc=f"pose refine {submap_id:03d}",
        leave=False,
    )
    views_per_step = max(1, min(cfg.pose_refine_views_per_step, num_frames))
    for _ in pbar:
        local_indices = np.random.choice(
            num_frames,
            size=views_per_step,
            replace=False,
        )
        local_ids = torch.from_numpy(local_indices).long().to(device)
        refined_c2ws = pose_adjust(c2ws_init[local_ids], local_ids)

        total_loss = 0.0
        for offset, local_idx in enumerate(local_indices):
            render, _ = rasterize_current(
                frozen_splats,
                refined_c2ws[offset],
                frame_Ks[local_idx],
                frame_widths[local_idx],
                frame_heights[local_idx],
                cfg.sh_degree,
                cfg.antialiased,
                cfg.near_plane,
                cfg.far_plane,
            )
            total_loss = total_loss + reconstruction_loss(
                render,
                frame_images[local_idx],
                cfg.ssim_lambda,
            )

        render_loss = total_loss / len(local_indices)
        prior_loss = pose_adjust.embeds.weight.square().mean()
        loss = render_loss + cfg.pose_refine_prior * prior_loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        pbar.set_postfix(render_loss=f"{render_loss.item():.4f}")

    with torch.no_grad():
        refined_c2ws = pose_adjust(c2ws_init, all_ids).detach()
    refined_list = [pose.detach() for pose in refined_c2ws]
    after_loss = evaluate_pose_refine_loss(
        frozen_splats,
        frame_images,
        frame_Ks,
        refined_list,
        frame_widths,
        frame_heights,
        cfg,
    )

    deltas = pose_adjust.embeds.weight.detach()
    translation_norms = deltas[:, :3].norm(dim=-1)
    rotation_6d_norms = deltas[:, 3:].norm(dim=-1)
    accepted = cfg.pose_refine_accept_worse or after_loss < before_loss
    output_c2ws = refined_list if accepted else frame_c2ws

    return output_c2ws, {
        "enabled": True,
        "accepted": bool(accepted),
        "before_loss": before_loss,
        "after_loss": after_loss,
        "loss_delta": before_loss - after_loss,
        "translation_delta_mean": float(translation_norms.mean().cpu()),
        "translation_delta_max": float(translation_norms.max().cpu()),
        "rotation_6d_delta_mean": float(rotation_6d_norms.mean().cpu()),
        "rotation_6d_delta_max": float(rotation_6d_norms.max().cpu()),
    }


def regularization_loss(splats: torch.nn.ParameterDict, cfg):
    loss = splats["means"].sum() * 0.0
    if cfg.opacity_reg > 0.0:
        loss = loss + cfg.opacity_reg * torch.sigmoid(splats["opacities"]).mean()
    if cfg.scale_reg > 0.0:
        loss = loss + cfg.scale_reg * torch.exp(splats["scales"]).mean()
    if cfg.sh_reg > 0.0:
        loss = loss + cfg.sh_reg * (
            splats["sh0"].square().mean() + splats["shN"].square().mean()
        )
    return loss


@torch.no_grad()
def clamp_splats_(splats: torch.nn.ParameterDict, cfg):
    if cfg.clamp_sh_value > 0.0:
        splats["sh0"].clamp_(-cfg.clamp_sh_value, cfg.clamp_sh_value)
        splats["shN"].clamp_(-cfg.clamp_sh_value, cfg.clamp_sh_value)
    if cfg.max_opacity < 1.0:
        max_logit = torch.logit(
            torch.tensor(cfg.max_opacity, device=splats["opacities"].device)
        )
        splats["opacities"].clamp_(max=max_logit)


@torch.no_grad()
def prune_splats_(splats: torch.nn.ParameterDict, scene_scale: float, cfg):
    num_before = int(splats["means"].shape[0])
    if num_before == 0:
        return 0

    mask = torch.ones(num_before, dtype=torch.bool, device=splats["means"].device)
    for value in splats.values():
        flat = value.reshape(num_before, -1)
        mask &= torch.isfinite(flat).all(dim=-1)

    opacities = torch.sigmoid(splats["opacities"])
    if cfg.prune_min_opacity > 0.0:
        mask &= opacities >= cfg.prune_min_opacity

    scales = torch.exp(splats["scales"])
    if cfg.prune_max_scale_ratio > 0.0:
        mask &= scales.max(dim=-1).values <= cfg.prune_max_scale_ratio * scene_scale
    if cfg.prune_min_scale > 0.0:
        mask &= scales.min(dim=-1).values >= cfg.prune_min_scale

    if cfg.prune_max_sh_abs > 0.0:
        sh_abs = torch.cat(
            [
                splats["sh0"].reshape(num_before, -1).abs(),
                splats["shN"].reshape(num_before, -1).abs(),
            ],
            dim=-1,
        ).max(dim=-1).values
        mask &= sh_abs <= cfg.prune_max_sh_abs

    if mask.sum() == 0:
        print("Pruning skipped because it would remove all Gaussians.")
        return 0

    for key in list(splats.keys()):
        splats[key] = torch.nn.Parameter(splats[key][mask].detach().clone())

    return num_before - int(mask.sum().item())


@torch.no_grad()
def overlap_prune_splats_(
    splats: torch.nn.ParameterDict,
    frozen_splats_cpu: Optional[Dict[str, torch.Tensor]],
    scene_scale: float,
    cfg,
):
    num_before = int(splats["means"].shape[0])
    if frozen_splats_cpu is None or num_before == 0:
        return {
            "enabled": bool(cfg.overlap_prune_after_train),
            "removed": 0,
            "reason": "no_frozen_map",
        }

    num_old = int(frozen_splats_cpu["means"].shape[0])
    if num_old == 0:
        return {
            "enabled": bool(cfg.overlap_prune_after_train),
            "removed": 0,
            "reason": "empty_frozen_map",
        }

    radius = cfg.overlap_prune_radius
    if radius <= 0.0:
        radius = cfg.overlap_prune_radius_ratio * scene_scale
    if radius <= 0.0:
        return {
            "enabled": bool(cfg.overlap_prune_after_train),
            "removed": 0,
            "reason": "non_positive_radius",
        }

    old_means = frozen_splats_cpu["means"].float()
    old_opacities = torch.sigmoid(frozen_splats_cpu["opacities"].float())
    if cfg.overlap_prune_max_old_points > 0 and num_old > cfg.overlap_prune_max_old_points:
        old_indices = torch.topk(
            old_opacities,
            k=cfg.overlap_prune_max_old_points,
        ).indices
        old_means = old_means[old_indices]
        old_opacities = old_opacities[old_indices]

    current_means_np = splats["means"].detach().float().cpu().numpy()
    old_means_np = old_means.cpu().numpy()
    nearest = NearestNeighbors(n_neighbors=1, algorithm="auto")
    nearest.fit(old_means_np)
    distances, neighbor_indices = nearest.kneighbors(current_means_np, return_distance=True)
    distances = distances[:, 0]
    neighbor_indices = neighbor_indices[:, 0]

    current_opacities = torch.sigmoid(splats["opacities"]).detach().cpu().numpy()
    neighbor_opacities = old_opacities[torch.from_numpy(neighbor_indices).long()].numpy()
    current_scales_max = torch.exp(splats["scales"]).max(dim=-1).values.detach().cpu().numpy()

    close = distances < radius
    lower_or_equal_opacity = current_opacities <= (
        neighbor_opacities + cfg.overlap_prune_opacity_margin
    )

    low_quality = np.zeros_like(close, dtype=bool)
    if cfg.overlap_prune_min_opacity > 0.0:
        low_quality |= current_opacities < cfg.overlap_prune_min_opacity
    if cfg.overlap_prune_max_scale_ratio > 0.0:
        low_quality |= current_scales_max > cfg.overlap_prune_max_scale_ratio * scene_scale

    remove = close & (lower_or_equal_opacity | low_quality)
    if cfg.overlap_prune_close_only:
        remove = close

    keep = torch.from_numpy(~remove).to(splats["means"].device)
    if int(keep.sum().item()) == 0:
        return {
            "enabled": True,
            "removed": 0,
            "reason": "would_remove_all",
            "num_before": num_before,
            "num_old_used": int(old_means.shape[0]),
            "radius": float(radius),
        }

    for key in list(splats.keys()):
        splats[key] = torch.nn.Parameter(splats[key][keep].detach().clone())

    removed = num_before - int(keep.sum().item())
    return {
        "enabled": True,
        "removed": removed,
        "num_before": num_before,
        "num_after": int(keep.sum().item()),
        "num_old_total": num_old,
        "num_old_used": int(old_means.shape[0]),
        "num_close": int(close.sum()),
        "radius": float(radius),
    }


def train_submap(
    submap_id: int,
    frame_indices: List[int],
    parser: Parser,
    cfg,
    device: str,
    frozen_splats_cpu: Optional[Dict[str, torch.Tensor]] = None,
):
    frame_images = []
    frame_Ks = []
    frame_c2ws = []
    frame_widths = []
    frame_heights = []
    frame_names = []

    for idx in frame_indices:
        camera_id = parser.camera_ids[idx]
        image, K, width, height = load_image(
            parser.image_paths[idx],
            parser.Ks_dict[camera_id],
            cfg.max_image_size,
            device,
        )
        frame_images.append(image)
        frame_Ks.append(K)
        frame_c2ws.append(torch.from_numpy(parser.camtoworlds[idx]).float().to(device))
        frame_widths.append(width)
        frame_heights.append(height)
        frame_names.append(parser.image_names[idx])

    pose_refine_summary = {
        "enabled": bool(cfg.enable_pose_refine),
        "accepted": False,
        "reason": "disabled",
    }
    if cfg.enable_pose_refine:
        refine_splats, refine_splat_stats = sample_visible_splats_to_device(
            frozen_splats_cpu,
            frame_c2ws,
            frame_Ks,
            frame_widths,
            frame_heights,
            cfg.max_pose_refine_points,
            cfg.near_plane,
            cfg.pose_refine_margin,
            cfg.pose_refine_min_opacity,
            cfg.pose_refine_max_scale_percentile,
            device,
        )
        if refine_splats is None:
            pose_refine_summary = {
                "enabled": True,
                "accepted": False,
                "reason": "no_refine_splats",
                "splat_stats": refine_splat_stats,
            }
        else:
            frame_c2ws, pose_refine_summary = refine_submap_poses(
                submap_id,
                frame_images,
                frame_Ks,
                frame_c2ws,
                frame_widths,
                frame_heights,
                refine_splats,
                cfg,
                device,
            )
            pose_refine_summary["splat_stats"] = refine_splat_stats
            del refine_splats
        print(f"Submap {submap_id:04d} pose refine: {pose_refine_summary}")

    frame_c2ws_np = [camtoworld.detach().cpu().numpy() for camtoworld in frame_c2ws]
    points_np, rgbs_np, point_indices = select_visible_points(
        parser.points,
        parser.points_rgb,
        frame_c2ws_np,
        [K.detach().cpu().numpy() for K in frame_Ks],
        frame_widths,
        frame_heights,
        cfg.max_points_per_submap,
        cfg.near_plane,
        min_visible_frames=cfg.min_visible_frames,
        reference_view=(
            len(frame_indices) - 1
            if cfg.init_from_preview_frame and cfg.preview_frame == "last"
            else len(frame_indices) // 2
            if cfg.init_from_preview_frame and cfg.preview_frame == "middle"
            else 0
            if cfg.init_from_preview_frame and cfg.preview_frame == "first"
            else None
        ),
    )

    splats = init_splats(
        points_np,
        rgbs_np,
        init_opacity=cfg.init_opacity,
        init_scale=cfg.init_scale,
        sh_degree=cfg.sh_degree,
        device=device,
    )
    optimizers = make_optimizers(splats, parser.scene_scale)
    strategy = None
    strategy_state = None
    if cfg.enable_densification:
        strategy = DefaultStrategy(
            prune_opa=cfg.prune_opa,
            grow_grad2d=cfg.grow_grad2d,
            refine_start_iter=cfg.refine_start_iter,
            refine_stop_iter=cfg.refine_stop_iter,
            refine_every=cfg.refine_every,
            reset_every=cfg.reset_every,
            verbose=cfg.verbose_densification,
        )
        strategy.check_sanity(splats, optimizers)
        strategy_state = strategy.initialize_state(scene_scale=parser.scene_scale)

    frozen_splats = None
    if cfg.render_frozen and frozen_splats_cpu is not None:
        frozen_splats = sample_splats_to_device(
            frozen_splats_cpu,
            cfg.max_frozen_points,
            device,
        )

    pbar = tqdm.tqdm(range(cfg.steps_per_submap), desc=f"submap {submap_id:03d}")
    for step in pbar:
        render_splats = merge_for_render(splats, frozen_splats)
        local_indices = np.random.choice(
            len(frame_indices),
            size=min(cfg.views_per_step, len(frame_indices)),
            replace=False,
        )
        total_loss = 0.0
        first_info = None
        for local_idx in local_indices:
            target = frame_images[local_idx]
            render, _, info = rasterize_current(
                render_splats,
                frame_c2ws[local_idx],
                frame_Ks[local_idx],
                frame_widths[local_idx],
                frame_heights[local_idx],
                cfg.sh_degree,
                cfg.antialiased,
                cfg.near_plane,
                cfg.far_plane,
                return_info=True,
            )
            total_loss = total_loss + reconstruction_loss(render, target, cfg.ssim_lambda)
            if first_info is None:
                first_info = info

        loss = total_loss / len(local_indices)
        loss = loss + regularization_loss(splats, cfg)
        info = first_info
        if strategy is not None:
            retain_strategy_grad(info, strategy.key_for_gradient)
        loss.backward()

        if strategy is not None:
            info_current = slice_strategy_info(
                info,
                len(splats["means"]),
                strategy.key_for_gradient,
            )
            strategy.step_post_backward(
                params=splats,
                optimizers=optimizers,
                state=strategy_state,
                step=step,
                info=info_current,
                packed=False,
            )

        for optimizer in optimizers.values():
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        clamp_splats_(splats, cfg)

        pbar.set_postfix(loss=f"{loss.item():.4f}", points=len(points_np))

    pruned = prune_splats_(splats, parser.scene_scale, cfg) if cfg.prune_after_train else 0
    if pruned > 0:
        print(f"Submap {submap_id:04d}: pruned {pruned} Gaussians after training.")

    overlap_prune_summary = {
        "enabled": bool(cfg.overlap_prune_after_train),
        "removed": 0,
        "reason": "disabled",
    }
    if cfg.overlap_prune_after_train:
        overlap_prune_summary = overlap_prune_splats_(
            splats,
            frozen_splats_cpu,
            parser.scene_scale,
            cfg,
        )
        if overlap_prune_summary.get("removed", 0) > 0:
            print(
                f"Submap {submap_id:04d}: overlap-pruned "
                f"{overlap_prune_summary['removed']} duplicate Gaussians."
            )

    if cfg.save_previews:
        if cfg.preview_frame == "first":
            preview_idx = 0
        elif cfg.preview_frame == "middle":
            preview_idx = len(frame_indices) // 2
        else:
            preview_idx = len(frame_indices) - 1
        render_splats = splats
        if cfg.preview_with_frozen:
            render_splats = merge_for_render(
                splats,
                sample_splats_to_device(frozen_splats_cpu, cfg.max_frozen_points, device)
                if cfg.render_frozen
                else None,
            )
        save_preview(
            os.path.join(cfg.result_dir, "previews"),
            submap_id,
            render_splats,
            frame_images[preview_idx],
            frame_c2ws[preview_idx],
            frame_Ks[preview_idx],
            frame_widths[preview_idx],
            frame_heights[preview_idx],
            cfg,
        )

    refined_camtoworlds = torch.stack(frame_c2ws).detach().cpu()
    if hasattr(parser, "T_world_submap"):
        T_world_submap = torch.from_numpy(parser.T_world_submap).float()
    else:
        T_world_submap = refined_camtoworlds[0].clone()
    T_submap_world = torch.linalg.inv(T_world_submap)
    local_state = transform_splats(splats_to_cpu(splats), T_submap_world)
    local_camtoworlds = T_submap_world[None] @ refined_camtoworlds

    return {
        "submap_id": submap_id,
        "frame_indices": frame_indices,
        "frame_names": frame_names,
        "point_indices": point_indices,
        "refined_camtoworlds": refined_camtoworlds,
        "local_camtoworlds": local_camtoworlds,
        "T_world_submap": T_world_submap,
        "splats_coord_frame": "submap_local",
        "pose_refine": pose_refine_summary,
        "overlap_prune": overlap_prune_summary,
        "splats": local_state,
    }


def concat_submaps(
    submap_states: List[Dict],
    graph_transforms: Optional[Dict[int, torch.Tensor]] = None,
):
    keys = submap_states[0]["splats"].keys()
    world_splats = []
    for state in submap_states:
        splats = state["splats"]
        if state.get("splats_coord_frame") == "submap_local":
            splats = transform_splats(
                splats,
                get_state_world_transform(state, graph_transforms),
            )
        world_splats.append(splats)

    return {key: torch.cat([splats[key] for splats in world_splats], dim=0) for key in keys}


def parse_args():
    parser = argparse.ArgumentParser(description="Minimal online keyframe Gaussian mapper.")
    parser.add_argument("--data_dir", required=True, help="COLMAP dataset root with images/ and sparse/0/")
    parser.add_argument("--result_dir", default="results/online_keyframe_map")
    parser.add_argument("--data_factor", type=int, default=1)
    parser.add_argument("--submap_size", type=int, default=8)
    parser.add_argument("--overlap", type=int, default=1)
    parser.add_argument("--steps_per_submap", type=int, default=300)
    parser.add_argument("--views_per_step", type=int, default=1, help="Number of submap keyframes rendered per optimization step")
    parser.add_argument("--max_points_per_submap", type=int, default=15000)
    parser.add_argument("--min_visible_frames", type=int, default=1, help="Keep initialization points visible in at least this many frames of the current submap")
    parser.add_argument("--init_from_preview_frame", action="store_true", help="Require init points to also be visible in the preview frame")
    parser.add_argument("--render_frozen", action="store_true", help="Render previous submaps as a frozen map while optimizing only the current submap")
    parser.add_argument("--max_frozen_points", type=int, default=30000, help="Maximum frozen old Gaussians used during current submap rendering")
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
    parser.add_argument("--enable_pose_refine", action="store_true", help="Refine current submap poses against the frozen local Gaussian map before training")
    parser.add_argument("--pose_refine_steps", type=int, default=50)
    parser.add_argument("--pose_refine_lr", type=float, default=1e-4)
    parser.add_argument("--pose_refine_prior", type=float, default=1e-2)
    parser.add_argument("--pose_refine_views_per_step", type=int, default=1)
    parser.add_argument("--max_pose_refine_points", type=int, default=80000)
    parser.add_argument("--pose_refine_margin", type=float, default=64.0)
    parser.add_argument("--pose_refine_min_opacity", type=float, default=0.03)
    parser.add_argument("--pose_refine_max_scale_percentile", type=float, default=75.0)
    parser.add_argument("--pose_refine_accept_worse", action="store_true", help="Accept refined poses even when render loss does not improve")
    parser.add_argument("--enable_densification", action="store_true", help="Enable DefaultStrategy densification on the current submap only")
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
    parser.add_argument("--overlap_prune_after_train", action="store_true", help="Remove duplicate/low-quality current Gaussians that overlap the frozen old map")
    parser.add_argument("--overlap_prune_radius", type=float, default=0.0, help="Absolute world-space overlap pruning radius. If <=0, use overlap_prune_radius_ratio * scene_scale")
    parser.add_argument("--overlap_prune_radius_ratio", type=float, default=0.003)
    parser.add_argument("--overlap_prune_min_opacity", type=float, default=0.03)
    parser.add_argument("--overlap_prune_max_scale_ratio", type=float, default=0.03)
    parser.add_argument("--overlap_prune_opacity_margin", type=float, default=0.0)
    parser.add_argument("--overlap_prune_max_old_points", type=int, default=200000)
    parser.add_argument("--overlap_prune_close_only", action="store_true", help="Aggressively remove every current Gaussian near the old map")
    parser.add_argument("--verbose_densification", action="store_true")
    parser.add_argument("--dynamic_keyframes", action="store_true", help="Build submaps from motion-selected keyframes instead of all frames")
    parser.add_argument("--kf_min_translation", type=float, default=0.03)
    parser.add_argument("--kf_min_rotation_deg", type=float, default=5.0)
    parser.add_argument("--kf_max_interval", type=int, default=10)
    parser.add_argument("--save_previews", action="store_true", help="Save GT/render preview PNGs after every submap")
    parser.add_argument("--preview_with_frozen", action="store_true", help="Include frozen old submaps in preview renders")
    parser.add_argument("--preview_frame", choices=["first", "middle", "last"], default="middle")
    parser.add_argument("--normalize_world_space", action="store_true")
    parser.add_argument("--max_submaps", type=int, default=0, help="Debug limit. 0 means process all submaps")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    cfg = parse_args()
    set_random_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(cfg.result_dir, exist_ok=True)
    os.makedirs(os.path.join(cfg.result_dir, "submaps"), exist_ok=True)

    parser = Parser(
        cfg.data_dir,
        factor=cfg.data_factor,
        normalize=cfg.normalize_world_space,
        test_every=10**9,
    )

    submap_states = []
    keyframe_indices = select_keyframe_indices(
        parser.camtoworlds,
        cfg.dynamic_keyframes,
        cfg.kf_min_translation,
        cfg.kf_min_rotation_deg,
        cfg.kf_max_interval,
    )
    keyframe_ranges = list(submap_ranges(len(keyframe_indices), cfg.submap_size, cfg.overlap))
    ranges = [[keyframe_indices[i] for i in frame_range] for frame_range in keyframe_ranges]
    if cfg.max_submaps > 0:
        ranges = ranges[: cfg.max_submaps]

    for submap_id, frame_indices in enumerate(ranges):
        frozen_splats_cpu = concat_submaps(submap_states) if submap_states else None
        state = train_submap(
            submap_id,
            frame_indices,
            parser,
            cfg,
            device,
            frozen_splats_cpu=frozen_splats_cpu,
        )
        submap_states.append(state)
        torch.save(state, os.path.join(cfg.result_dir, "submaps", f"submap_{submap_id:04d}.pt"))

        manifest = {
            "data_dir": cfg.data_dir,
            "num_submaps": len(submap_states),
            "submaps": [
                {
                    "submap_id": item["submap_id"],
                    "frame_indices": item["frame_indices"],
                    "frame_names": item["frame_names"],
                    "num_gaussians": int(item["splats"]["means"].shape[0]),
                    "pose_refine": item.get("pose_refine"),
                    "overlap_prune": item.get("overlap_prune"),
                }
                for item in submap_states
            ],
        }
        with open(os.path.join(cfg.result_dir, "manifest.json"), "w") as f:
            json.dump(manifest, f, indent=2)

    if submap_states:
        global_splats = concat_submaps(submap_states)
        torch.save(
            {"step": cfg.steps_per_submap, "splats": global_splats},
            os.path.join(cfg.result_dir, "online_global_splats.pt"),
        )
        print(
            "Saved online map:",
            os.path.join(cfg.result_dir, "online_global_splats.pt"),
            "with",
            int(global_splats["means"].shape[0]),
            "Gaussians",
        )


if __name__ == "__main__":
    main()
