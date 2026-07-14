# VGGT-SLAM2 + Online 3DGS Mapping Demo

This package contains the modified files and launch commands for an online
submap-level Gaussian mapping demo:

```text
VGGT-SLAM2 producer  ->  submap_XXXXXX.npz stream  ->  gsplat consumer
RGB sequence         ->  pose/K/points              ->  online Gaussian map
```

The live viewer shows both:

```text
1. the growing VGGT-SLAM2 camera trajectory
2. the progressively trained 3D Gaussian scene
```

This repository is not a full fork of VGGT-SLAM or gsplat. It is a compact
patch package: install the original projects first, then copy these modified
files into them.


## 1. Required Base Projects

Prepare two repositories on the target machine:

```text
/path/to/VGGT-SLAM
/path/to/gsplat
```

Recommended environment names used in the commands:

```text
vggt-slam    # for VGGT-SLAM2
gsplat_env   # for gsplat
```

The original code should already be runnable before applying this package.


## 2. Install This Patch Into Existing Repos

From this package directory:

```bash
cd /path/to/VGGT_GS_Online_Demo_GitHub

bash scripts/install_into_existing_repos.sh \
  /path/to/VGGT-SLAM \
  /path/to/gsplat
```

Example on the current machine:

```bash
bash scripts/install_into_existing_repos.sh \
  /home/bear/桌面/VGGT-SLAM \
  /home/bear/桌面/gsplat
```

This copies:

```text
modified_files/VGGT-SLAM/main.py
modified_files/VGGT-SLAM/vggt_slam/map.py
modified_files/VGGT-SLAM/third_party/.../dinov2.py

modified_files/gsplat/examples/online_keyframe_mapper.py
modified_files/gsplat/examples/streaming_keyframe_mapper.py
modified_files/gsplat/examples/simple_viewer.py
modified_files/gsplat/examples/pose_refine_demo.py
```


## 3. Live Streaming Demo

Start the gsplat consumer first.

Terminal 1:

```bash
cd /path/to/gsplat/examples
conda activate gsplat_env

CUDA_VISIBLE_DEVICES=0 python streaming_keyframe_mapper.py \
  --stream_dir /tmp/vggt_gs_stream/live_office_loop \
  --result_dir results/live_stream_demo \
  --enable_live_viewer \
  --viewer_port 8081 \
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
```

Open:

```text
http://localhost:8081
```

Terminal 2:

```bash
cd /path/to/VGGT-SLAM
conda activate vggt-slam

CUDA_VISIBLE_DEVICES=0 python3 main.py \
  --image_folder office_loop \
  --submap_size 4 \
  --max_loops 0 \
  --stream_3dgs_dir /tmp/vggt_gs_stream/live_office_loop \
  --stream_3dgs_max_points 50000
```

Expected behavior:

```text
1. VGGT-SLAM2 writes submap_XXXXXX.npz files.
2. The live viewer immediately adds the new trajectory/frustums.
3. gsplat trains the current Gaussian submap.
4. The live viewer updates the Gaussian scene after each submap finishes.
```


## 4. Offline Baseline

Export COLMAP-style data from VGGT-SLAM2:

```bash
cd /path/to/VGGT-SLAM
conda activate vggt-slam

CUDA_VISIBLE_DEVICES=0 python3 main.py \
  --image_folder office_loop \
  --max_loops 1 \
  --vis_map \
  --export_3dgs_dir exports/office_loop_colmap \
  --export_3dgs_max_points 100000
```

Train offline submap Gaussians:

```bash
cd /path/to/gsplat/examples
conda activate gsplat_env

CUDA_VISIBLE_DEVICES=0 python online_keyframe_mapper.py \
  --data_dir /path/to/VGGT-SLAM/exports/office_loop_colmap \
  --data_factor 1 \
  --result_dir results/online_v2_per_frameK \
  --submap_size 4 \
  --overlap 1 \
  --steps_per_submap 800 \
  --views_per_step 2 \
  --max_points_per_submap 20000 \
  --min_visible_frames 3 \
  --init_from_preview_frame \
  --preview_frame middle \
  --max_image_size 640 \
  --sh_degree 2 \
  --ssim_lambda 0.2 \
  --render_frozen \
  --max_frozen_points 15000 \
  --save_previews
```


## 5. Shared-K Baseline

Check K statistics:

```bash
python scripts/check_k_stats.py \
  --cameras /path/to/VGGT-SLAM/exports/office_loop_colmap/sparse/0/cameras.txt
```

Create a shared-K copy:

```bash
python scripts/make_shared_k_colmap.py \
  --src /path/to/VGGT-SLAM/exports/office_loop_colmap \
  --dst /path/to/VGGT-SLAM/exports/office_loop_colmap_sharedK
```

Then train with:

```bash
CUDA_VISIBLE_DEVICES=0 python online_keyframe_mapper.py \
  --data_dir /path/to/VGGT-SLAM/exports/office_loop_colmap_sharedK \
  --data_factor 1 \
  --result_dir results/online_v2_sharedK \
  --submap_size 4 \
  --overlap 1 \
  --steps_per_submap 800 \
  --views_per_step 2 \
  --max_points_per_submap 20000 \
  --min_visible_frames 3 \
  --init_from_preview_frame \
  --preview_frame middle \
  --max_image_size 640 \
  --sh_degree 2 \
  --ssim_lambda 0.2 \
  --render_frozen \
  --max_frozen_points 15000 \
  --save_previews
```


## 6. Pose Refinement Demo

```bash
cd /path/to/gsplat/examples
conda activate gsplat_env

CUDA_VISIBLE_DEVICES=0 python pose_refine_demo.py \
  --data_dir /path/to/VGGT-SLAM/exports/office_loop_colmap_sharedK \
  --ckpt results/online_v2_sharedK/online_global_splats.pt \
  --result_dir results/pose_refine_demo_sharedK \
  --image_index 20 \
  --max_image_size 640 \
  --max_gaussians 100000 \
  --visibility_margin 64 \
  --min_opacity 0.03 \
  --max_scale_percentile 75 \
  --steps 300 \
  --lr 1e-4 \
  --pose_prior 1e-2 \
  --ssim_lambda 0.2 \
  --sh_degree 2
```


## 7. Current Limitations

Current implemented scope:

```text
submap-level online Gaussian mapping
live trajectory + live Gaussian viewer
optional pose refinement
shared-K baseline utilities
optional pruning and densification hooks
```

Not fully implemented yet:

```text
loop-closure-consistent Gaussian submap graph
submap-local Gaussian coordinates with global transform updates
overlap fusion / duplicate Gaussian removal
full production-grade densification tuning
```

For papers or demos, describe this as:

```text
VGGT-SLAM2-guided submap-level online Gaussian mapping.
```

Do not claim loop-closure-consistent Gaussian SLAM unless V5 is implemented.


## 8. Optional Overlap Pruning

To reduce repeated Gaussians in overlapping submap regions, enable:

```bash
--overlap_prune_after_train \
--overlap_prune_radius_ratio 0.003 \
--overlap_prune_min_opacity 0.03 \
--overlap_prune_max_scale_ratio 0.03 \
--overlap_prune_max_old_points 200000
```

This performs a lightweight duplicate-removal step after each current submap is
trained:

```text
current submap Gaussian
  -> nearest old-map Gaussian
  -> remove current Gaussian if it is too close and lower-quality
```

It is not full submap fusion, but it can reduce thick walls, repeated splats,
and some overlap-region haze.
