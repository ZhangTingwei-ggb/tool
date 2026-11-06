#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""将 .mat 推理结果可视化为 RGB 图片，颜色与 rgb_mark.py / compute_metrics.py 的类别定义一致。"""

import argparse
from pathlib import Path

import numpy as np
import scipy.io as sio
from PIL import Image


COLOR_MAP = {
    0: (255, 255, 255),  # background
    1: (255, 0, 0),      # abnormal_epi
    2: (255, 255, 0),    # normal_epi
    3: (0, 0, 255),      # inflammatory
    4: (0, 255, 0),      # muscle
    5: (255, 97, 0),     # stroma
    6: (160, 32, 240),   # debris
    7: (0, 255, 255),    # mucous
    8: (192, 192, 192),  # adipose
    255: (0, 0, 0),      # unknown -> 黑色
}


def load_class_map(mat_path: Path):
    data = sio.loadmat(str(mat_path), squeeze_me=True)

    for key in ["pclass", "mask", "pred", "result", "class_map"]:
        if key in data:
            arr = np.asarray(data[key])
            if arr.ndim == 3 and arr.shape[-1] == 1:
                arr = arr[:, :, 0]
            if arr.ndim == 2:
                return arr.astype(np.int32)

    for key, value in data.items():
        if key.startswith("__"):
            continue
        if isinstance(value, np.ndarray):
            arr = np.asarray(value)
            if arr.ndim == 2:
                return arr.astype(np.int32)
            if arr.ndim == 3 and arr.shape[-1] == 1:
                return arr[:, :, 0].astype(np.int32)

    raise ValueError(f"未找到 2D class map: {mat_path}")


def class_map_to_rgb(class_map: np.ndarray) -> np.ndarray:
    h, w = class_map.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)

    for class_id, color in COLOR_MAP.items():
        mask = class_map == class_id
        rgb[mask] = color

    return rgb


def visualize_mat(mat_path: Path, output_path: Path):
    class_map = load_class_map(mat_path)
    rgb = class_map_to_rgb(class_map)
    Image.fromarray(rgb, mode="RGB").save(output_path)
    print(f"{mat_path} -> {output_path}")


def main():
    parser = argparse.ArgumentParser(description="将 .mat 推理类别图转换成 RGB 可视化图）")
    parser.add_argument("--mat_dir", type=str, required=True, help="MAT 文件目录，例如 test/input/infer/pclass_mat")
    parser.add_argument("--output_dir", type=str, required=True, help="输出 RGB 图目录")
    args = parser.parse_args()

    input_dir = Path(args.mat_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    mat_files = sorted(input_dir.glob("*.mat"))
    if not mat_files:
        raise FileNotFoundError(f"没有在 {input_dir} 中找到 .mat 文件")

    for mat_file in mat_files:
        out_file = output_dir / f"{mat_file.stem}.png"
        visualize_mat(mat_file, out_file)

    print(f"共处理 {len(mat_files)} 个 MAT 文件，输出目录: {output_dir}")


if __name__ == "__main__":
    main()
