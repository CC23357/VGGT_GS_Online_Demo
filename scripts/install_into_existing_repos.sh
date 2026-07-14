#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -ne 2 ]; then
  echo "Usage: bash scripts/install_into_existing_repos.sh /path/to/VGGT-SLAM /path/to/gsplat"
  exit 1
fi

VGGT_SLAM_DIR="$1"
GSPLAT_DIR="$2"
PACKAGE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ ! -d "$VGGT_SLAM_DIR" ]; then
  echo "VGGT-SLAM directory does not exist: $VGGT_SLAM_DIR"
  exit 1
fi

if [ ! -d "$GSPLAT_DIR" ]; then
  echo "gsplat directory does not exist: $GSPLAT_DIR"
  exit 1
fi

echo "Installing VGGT-SLAM modified files..."
mkdir -p "$VGGT_SLAM_DIR/vggt_slam"
mkdir -p "$VGGT_SLAM_DIR/third_party/salad/salad/models_salad/backbones"
cp "$PACKAGE_DIR/modified_files/VGGT-SLAM/main.py" \
  "$VGGT_SLAM_DIR/main.py"
cp "$PACKAGE_DIR/modified_files/VGGT-SLAM/vggt_slam/map.py" \
  "$VGGT_SLAM_DIR/vggt_slam/map.py"
cp "$PACKAGE_DIR/modified_files/VGGT-SLAM/third_party/salad/salad/models_salad/backbones/dinov2.py" \
  "$VGGT_SLAM_DIR/third_party/salad/salad/models_salad/backbones/dinov2.py"

echo "Installing gsplat modified files..."
mkdir -p "$GSPLAT_DIR/examples"
cp "$PACKAGE_DIR/modified_files/gsplat/examples/online_keyframe_mapper.py" \
  "$GSPLAT_DIR/examples/online_keyframe_mapper.py"
cp "$PACKAGE_DIR/modified_files/gsplat/examples/streaming_keyframe_mapper.py" \
  "$GSPLAT_DIR/examples/streaming_keyframe_mapper.py"
cp "$PACKAGE_DIR/modified_files/gsplat/examples/simple_viewer.py" \
  "$GSPLAT_DIR/examples/simple_viewer.py"
cp "$PACKAGE_DIR/modified_files/gsplat/examples/pose_refine_demo.py" \
  "$GSPLAT_DIR/examples/pose_refine_demo.py"

echo "Done."
echo "Next:"
echo "  1. Start gsplat consumer from: $GSPLAT_DIR/examples"
echo "  2. Start VGGT-SLAM producer from: $VGGT_SLAM_DIR"

