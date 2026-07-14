import argparse
import json
import os

import imageio.v2 as imageio
import numpy as np
import torch
import torch.nn.functional as F
import tqdm

from datasets.colmap import Parser
from online_keyframe_mapper import load_image, rasterize_current, reconstruction_loss
from utils import CameraOptModule, set_random_seed


def load_splats_cpu(ckpt_path: str):
    return torch.load(ckpt_path, map_location="cpu")["splats"]


def select_splats_for_view(
    splats_cpu,
    camtoworld: torch.Tensor,
    K: torch.Tensor,
    width: int,
    height: int,
    max_gaussians: int,
    near_plane: float,
    visibility_margin: float,
    min_opacity: float,
    max_scale: float,
    max_scale_percentile: float,
    visible_only: bool,
    device: str,
):
    num_gaussians = int(splats_cpu["means"].shape[0])
    indices = torch.arange(num_gaussians)
    num_visible = num_gaussians
    num_quality = num_gaussians

    quality = torch.ones(num_gaussians, dtype=torch.bool)
    if min_opacity > 0.0:
        opacities = torch.sigmoid(splats_cpu["opacities"].float())
        quality &= opacities >= min_opacity

    scales_max = None
    if max_scale > 0.0 or max_scale_percentile > 0.0:
        scales_max = torch.exp(splats_cpu["scales"].float()).max(dim=-1).values
        if max_scale > 0.0:
            quality &= scales_max <= max_scale

    if visible_only:
        means = splats_cpu["means"].float()
        worldtocam = torch.linalg.inv(camtoworld.detach().cpu())
        R = worldtocam[:3, :3]
        t = worldtocam[:3, 3]
        points_cam = means @ R.T + t
        z = points_cam[:, 2]
        K_cpu = K.detach().cpu()
        x = K_cpu[0, 0] * points_cam[:, 0] / torch.clamp(z, min=near_plane) + K_cpu[0, 2]
        y = K_cpu[1, 1] * points_cam[:, 1] / torch.clamp(z, min=near_plane) + K_cpu[1, 2]
        visible = (
            (z > near_plane)
            & (x >= -visibility_margin)
            & (x < width + visibility_margin)
            & (y >= -visibility_margin)
            & (y < height + visibility_margin)
        )
        visible_indices = torch.nonzero(visible, as_tuple=False).squeeze(-1)
        num_visible = int(visible_indices.numel())
        if (
            max_scale_percentile > 0.0
            and scales_max is not None
            and num_visible > 0
        ):
            percentile = min(max(max_scale_percentile, 0.0), 100.0) / 100.0
            scale_limit = torch.quantile(scales_max[visible_indices], percentile)
            quality &= scales_max <= scale_limit

        quality_visible = visible & quality
        quality_visible_indices = torch.nonzero(quality_visible, as_tuple=False).squeeze(-1)
        if int(quality_visible_indices.numel()) > 0:
            indices = quality_visible_indices
        elif num_visible > 0:
            indices = visible_indices
    elif max_scale_percentile > 0.0 and scales_max is not None:
        percentile = min(max(max_scale_percentile, 0.0), 100.0) / 100.0
        scale_limit = torch.quantile(scales_max, percentile)
        quality &= scales_max <= scale_limit
        quality_indices = torch.nonzero(quality, as_tuple=False).squeeze(-1)
        if int(quality_indices.numel()) > 0:
            indices = quality_indices

    num_quality = int(quality.sum().item())

    if max_gaussians > 0 and int(indices.numel()) > max_gaussians:
        chosen = torch.randperm(int(indices.numel()))[:max_gaussians]
        indices = indices[chosen]

    splats = {key: value[indices].to(device).detach() for key, value in splats_cpu.items()}
    return splats, num_gaussians, num_visible, num_quality, int(indices.numel())


@torch.no_grad()
def save_comparison(path, target, before, after):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    canvas = torch.cat(
        [
            target.clamp(0.0, 1.0),
            before.clamp(0.0, 1.0),
            after.clamp(0.0, 1.0),
        ],
        dim=1,
    )
    imageio.imwrite(path, (canvas.cpu().numpy() * 255).astype(np.uint8))


def pose_delta_stats(pose_module: CameraOptModule):
    delta = pose_module.embeds.weight.detach()[0]
    translation_norm = float(delta[:3].norm().cpu())
    rotation_6d_norm = float(delta[3:].norm().cpu())
    return translation_norm, rotation_6d_norm


def parse_args():
    parser = argparse.ArgumentParser(description="Offline V3 pose refinement demo.")
    parser.add_argument("--data_dir", required=True, help="COLMAP dataset root")
    parser.add_argument("--ckpt", required=True, help="V2 online_global_splats.pt checkpoint")
    parser.add_argument("--result_dir", default="results/pose_refine_demo")
    parser.add_argument("--image_index", type=int, default=0)
    parser.add_argument("--data_factor", type=int, default=1)
    parser.add_argument("--max_image_size", type=int, default=640)
    parser.add_argument("--max_gaussians", type=int, default=60000)
    parser.add_argument("--disable_visible_filter", action="store_true")
    parser.add_argument("--visibility_margin", type=float, default=64.0)
    parser.add_argument("--min_opacity", type=float, default=0.0)
    parser.add_argument("--max_scale", type=float, default=0.0)
    parser.add_argument("--max_scale_percentile", type=float, default=0.0)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--pose_prior", type=float, default=1e-2)
    parser.add_argument("--ssim_lambda", type=float, default=0.2)
    parser.add_argument("--sh_degree", type=int, default=2)
    parser.add_argument("--near_plane", type=float, default=0.01)
    parser.add_argument("--far_plane", type=float, default=1e10)
    parser.add_argument("--antialiased", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    cfg = parse_args()
    set_random_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(cfg.result_dir, exist_ok=True)

    parser = Parser(
        cfg.data_dir,
        factor=cfg.data_factor,
        normalize=False,
        test_every=10**9,
    )
    image_index = min(max(cfg.image_index, 0), len(parser.image_paths) - 1)
    camera_id = parser.camera_ids[image_index]
    target, K, width, height = load_image(
        parser.image_paths[image_index],
        parser.Ks_dict[camera_id],
        cfg.max_image_size,
        device,
    )
    camtoworld_init = torch.from_numpy(parser.camtoworlds[image_index]).float().to(device)

    splats_cpu = load_splats_cpu(cfg.ckpt)
    (
        splats,
        num_gaussians_total,
        num_gaussians_visible,
        num_gaussians_quality,
        num_gaussians_used,
    ) = select_splats_for_view(
        splats_cpu,
        camtoworld_init,
        K,
        width,
        height,
        cfg.max_gaussians,
        cfg.near_plane,
        cfg.visibility_margin,
        cfg.min_opacity,
        cfg.max_scale,
        cfg.max_scale_percentile,
        visible_only=not cfg.disable_visible_filter,
        device=device,
    )

    with torch.no_grad():
        before, _ = rasterize_current(
            splats,
            camtoworld_init,
            K,
            width,
            height,
            cfg.sh_degree,
            cfg.antialiased,
            cfg.near_plane,
            cfg.far_plane,
        )
        before_loss = float(reconstruction_loss(before, target, cfg.ssim_lambda).cpu())

    pose_adjust = CameraOptModule(1).to(device)
    pose_adjust.zero_init()
    optimizer = torch.optim.Adam(pose_adjust.parameters(), lr=cfg.lr)
    image_id = torch.zeros((), dtype=torch.long, device=device)

    pbar = tqdm.tqdm(range(cfg.steps), desc=f"refine image {image_index}")
    for _ in pbar:
        refined_c2w = pose_adjust(camtoworld_init[None], image_id[None])[0]
        render, _ = rasterize_current(
            splats,
            refined_c2w,
            K,
            width,
            height,
            cfg.sh_degree,
            cfg.antialiased,
            cfg.near_plane,
            cfg.far_plane,
        )
        render_loss = reconstruction_loss(render, target, cfg.ssim_lambda)
        prior_loss = pose_adjust.embeds.weight.square().mean()
        loss = render_loss + cfg.pose_prior * prior_loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        pbar.set_postfix(render_loss=f"{render_loss.item():.4f}", total=f"{loss.item():.4f}")

    with torch.no_grad():
        refined_c2w = pose_adjust(camtoworld_init[None], image_id[None])[0]
        after, _ = rasterize_current(
            splats,
            refined_c2w,
            K,
            width,
            height,
            cfg.sh_degree,
            cfg.antialiased,
            cfg.near_plane,
            cfg.far_plane,
        )
        after_loss = float(reconstruction_loss(after, target, cfg.ssim_lambda).cpu())

    save_comparison(
        os.path.join(cfg.result_dir, f"pose_refine_{image_index:06d}.png"),
        target,
        before,
        after,
    )

    translation_norm, rotation_6d_norm = pose_delta_stats(pose_adjust)
    summary = {
        "image_index": image_index,
        "image_name": parser.image_names[image_index],
        "before_loss": before_loss,
        "after_loss": after_loss,
        "loss_delta": before_loss - after_loss,
        "translation_delta_norm": translation_norm,
        "rotation_6d_delta_norm": rotation_6d_norm,
        "num_gaussians_total": num_gaussians_total,
        "num_gaussians_visible": num_gaussians_visible,
        "num_gaussians_quality": num_gaussians_quality,
        "num_gaussians_used": num_gaussians_used,
        "visible_filter": not cfg.disable_visible_filter,
        "min_opacity": cfg.min_opacity,
        "max_scale": cfg.max_scale,
        "max_scale_percentile": cfg.max_scale_percentile,
        "comparison_path": os.path.join(cfg.result_dir, f"pose_refine_{image_index:06d}.png"),
    }
    with open(os.path.join(cfg.result_dir, f"pose_refine_{image_index:06d}.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
