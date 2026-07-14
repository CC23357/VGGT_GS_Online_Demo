# Architecture

## Online Data Flow

```text
RGB images
   |
   v
VGGT-SLAM2 producer
   |
   |  per submap:
   |  - image paths
   |  - camera-to-world poses
   |  - intrinsics K
   |  - 3D points
   |  - point colors
   v
stream_dir/submap_XXXXXX.npz
   |
   v
gsplat streaming consumer
   |
   |  train one local Gaussian submap
   v
submaps/submap_XXXX.pt
   |
   v
online_global_splats.pt
```

## Live Viewer

The live viewer is started by `streaming_keyframe_mapper.py`:

```text
--enable_live_viewer
```

It updates two things:

```text
1. Trajectory/frustums:
   Updated immediately after a new VGGT-SLAM2 bundle is discovered.

2. Gaussian scene:
   Updated after the current 3DGS submap has finished training.
```

This makes the browser show:

```text
VGGT-SLAM2 trajectory grows first,
then the Gaussian scene catches up submap by submap.
```

## Why Two Processes?

VGGT-SLAM2 and gsplat often use different Python/conda environments. A file-based
producer-consumer queue avoids forcing both systems into one Python process.

```text
Terminal 1: gsplat_env   -> streaming_keyframe_mapper.py
Terminal 2: vggt-slam    -> main.py --stream_3dgs_dir ...
```

## Current Map Representation

The current global map is a concatenation of local Gaussian submaps:

```text
global_splats = concat(submap_0, submap_1, ..., submap_N)
```

This is sufficient for the current submap-level online demo.

It is not yet a loop-closure-consistent Gaussian map. For that, future work should
store Gaussians in local submap coordinates and render them through a global
submap transform graph.

