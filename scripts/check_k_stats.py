import argparse
import numpy as np


def read_pinhole_intrinsics(cameras_path):
    vals = []
    with open(cameras_path, "r") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            model = parts[1]
            if model != "PINHOLE":
                raise ValueError(f"Only PINHOLE cameras are supported, got {model}")
            vals.append([float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])])
    if not vals:
        raise ValueError(f"No cameras found in {cameras_path}")
    return np.asarray(vals, dtype=np.float64)


def main():
    parser = argparse.ArgumentParser(description="Print fx/fy/cx/cy statistics from COLMAP cameras.txt.")
    parser.add_argument("--cameras", required=True)
    args = parser.parse_args()

    vals = read_pinhole_intrinsics(args.cameras)
    names = ["fx", "fy", "cx", "cy"]
    for i, name in enumerate(names):
        print(
            name,
            "mean", float(vals[:, i].mean()),
            "std", float(vals[:, i].std()),
            "min", float(vals[:, i].min()),
            "max", float(vals[:, i].max()),
        )


if __name__ == "__main__":
    main()

