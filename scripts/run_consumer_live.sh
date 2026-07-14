#!/usr/bin/env bash
set -euo pipefail

GSPLAT_EXAMPLES_DIR="${GSPLAT_EXAMPLES_DIR:-/home/bear/桌面/gsplat/examples}"
STREAM_DIR="${STREAM_DIR:-/home/bear/桌面/vggt_gs_stream/live_office_loop}"
RESULT_DIR="${RESULT_DIR:-results/live_stream_demo}"
VIEWER_PORT="${VIEWER_PORT:-8081}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"

cd "$GSPLAT_EXAMPLES_DIR"

CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" python streaming_keyframe_mapper.py \
  --stream_dir "$STREAM_DIR" \
  --result_dir "$RESULT_DIR" \
  --enable_live_viewer \
  --viewer_port "$VIEWER_PORT" \
  --viewer_max_gaussians 200000 \
  --viewer_trajectory_stride 5 \
  --viewer_trajectory_scale 0.05 \
  --stop_when_done \
  --keep_viewer_open \
  --steps_per_submap 300 \
  --views_per_step 1 \
  --max_points_per_submap 15000 \
  --max_image_size 480 \
  --sh_degree 2 \
  --ssim_lambda 0.2 \
  --render_frozen \
  --max_frozen_points 15000 \
  --save_previews

