#!/usr/bin/env bash
set -euo pipefail

VGGT_SLAM_DIR="${VGGT_SLAM_DIR:-/home/bear/桌面/VGGT-SLAM}"
IMAGE_FOLDER="${IMAGE_FOLDER:-office_loop}"
STREAM_DIR="${STREAM_DIR:-/home/bear/桌面/vggt_gs_stream/live_office_loop}"
CUDA_DEVICE="${CUDA_DEVICE:-0}"

cd "$VGGT_SLAM_DIR"

CUDA_VISIBLE_DEVICES="$CUDA_DEVICE" python3 main.py \
  --image_folder "$IMAGE_FOLDER" \
  --submap_size 4 \
  --max_loops 0 \
  --stream_3dgs_dir "$STREAM_DIR" \
  --stream_3dgs_max_points 50000

