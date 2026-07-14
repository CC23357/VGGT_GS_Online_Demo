import argparse
import os
import shutil
from pathlib import Path

import numpy as np


def read_intrinsics(cameras_path):
    vals = []
    with open(cameras_path, "r") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            if parts[1] != "PINHOLE":
                raise ValueError(f"Only PINHOLE cameras are supported, got {parts[1]}")
            vals.append([float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])])
    if not vals:
        raise ValueError(f"No cameras found in {cameras_path}")
    return np.asarray(vals, dtype=np.float64)


def rewrite_cameras(cameras_path, shared_k):
    fx, fy, cx, cy = shared_k
    lines = []
    with open(cameras_path, "r") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                lines.append(line)
                continue
            parts = line.split()
            parts[4] = f"{fx:.8f}"
            parts[5] = f"{fy:.8f}"
            parts[6] = f"{cx:.8f}"
            parts[7] = f"{cy:.8f}"
            lines.append(" ".join(parts) + "\n")
    with open(cameras_path, "w") as f:
        f.writelines(lines)


def main():
    parser = argparse.ArgumentParser(description="Copy a COLMAP text dataset and replace all PINHOLE intrinsics with shared mean K.")
    parser.add_argument("--src", required=True, help="Source COLMAP dataset root")
    parser.add_argument("--dst", required=True, help="Destination COLMAP dataset root")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    if not src.exists():
        raise FileNotFoundError(src)
    if dst.exists():
        if not args.overwrite:
            raise FileExistsError(f"{dst} exists. Use --overwrite to replace it.")
        shutil.rmtree(dst)

    shutil.copytree(src, dst, symlinks=True)
    cameras_path = dst / "sparse" / "0" / "cameras.txt"
    if not cameras_path.exists():
        cameras_path = dst / "sparse" / "cameras.txt"
    if not cameras_path.exists():
        raise FileNotFoundError(f"Could not find cameras.txt under {dst}")

    vals = read_intrinsics(cameras_path)
    shared_k = vals.mean(axis=0)
    rewrite_cameras(cameras_path, shared_k)

    print("Created shared-K COLMAP dataset:", os.fspath(dst))
    print("shared K:", " ".join(f"{v:.8f}" for v in shared_k))


if __name__ == "__main__":
    main()

