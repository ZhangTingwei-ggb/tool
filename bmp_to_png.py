#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BMP 批量转 PNG
"""

import os
import cv2
from glob import glob

# ================= 用户配置 =================
INPUT_DIR = "/media/linjiatai/086399513677BED7/zhang/dataset/gland/GlaS/image"

OUTPUT_DIR = "/media/linjiatai/086399513677BED7/zhang/dataset/gland/GlaS/image_png"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================= 批量执行 =================
bmp_files = sorted(glob(os.path.join(INPUT_DIR, "*.bmp")) +
                   glob(os.path.join(INPUT_DIR, "*.BMP")))

print(f"共找到 {len(bmp_files)} 个 BMP 文件")

for i, bmp_path in enumerate(bmp_files, 1):
    basename = os.path.splitext(os.path.basename(bmp_path))[0]
    out_path = os.path.join(OUTPUT_DIR, f"{basename}.png")

    try:
        img = cv2.imread(bmp_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError("无法读取")

        cv2.imwrite(out_path, img)
        print(f"[{i}/{len(bmp_files)}] [OK] {basename}.png")

    except Exception as e:
        print(f"[{i}/{len(bmp_files)}] [FAIL] {basename}: {e}")

print(f"\n全部完成！输出目录: {OUTPUT_DIR}")
