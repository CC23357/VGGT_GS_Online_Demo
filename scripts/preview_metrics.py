import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image


def image_metrics(path):
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    height, width, _ = image.shape
    mid = width // 2
    target = image[:, :mid]
    render = image[:, mid : mid * 2]
    if target.shape != render.shape:
        raise ValueError(f"Preview image does not look like target|render: {path}")
    mae = float(np.mean(np.abs(target - render)))
    mse = float(np.mean((target - render) ** 2))
    psnr = float(-10.0 * math.log10(max(mse, 1e-12)))
    return mae, psnr


def summarize(preview_dir):
    paths = sorted(Path(preview_dir).glob("submap_*.png"))
    if not paths:
        raise ValueError(f"No preview pngs found in {preview_dir}")
    values = [image_metrics(path) for path in paths]
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": len(paths),
        "mae_mean": float(arr[:, 0].mean()),
        "mae_median": float(np.median(arr[:, 0])),
        "psnr_mean": float(arr[:, 1].mean()),
        "psnr_median": float(np.median(arr[:, 1])),
    }


def main():
    parser = argparse.ArgumentParser(description="Compute simple target-vs-render metrics from preview PNGs.")
    parser.add_argument("--preview_dir", required=True)
    args = parser.parse_args()

    stats = summarize(args.preview_dir)
    for key, value in stats.items():
        print(key, value)


if __name__ == "__main__":
    main()

