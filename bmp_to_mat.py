#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BMP 批量转 .mat (鲁棒版)
适配: 黑底 + 任意颜色/灰度前景 (不必是255)
"""

import os
import cv2
import numpy as np
import scipy.io as sio
from glob import glob
from tqdm import tqdm
from skimage import measure

# ================= 用户配置 =================
INPUT_DIR = "/media/linjiatai/086399513677BED7/zhang/dataset/GlaS/labels"
OUTPUT_DIR = "/media/linjiatai/086399513677BED7/zhang/dataset/GlaS/labels_mat"

MIN_AREA = 10       # 过滤噪点，如果线体很细很小，可以改成 5 或 1
CONNECTIVITY = 2    # 2=8连通, 1=4连通

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ================= 核心处理 =================
def process_bmp(bmp_path):
    # 1. 读取 (OpenCV 默认读 BGR)
    img = cv2.imread(bmp_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"无法读取: {bmp_path}")
    
    # 2. 转成单通道灰度
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()
    
    # 3. 【关键】非黑即前景！不管前景是128/200/255还是彩色
    # 只要像素值 > 0 就是前景
    binary = (gray > 0).astype(np.uint8)
    
    # （可选）如果前景是细线/轮廓，可以先轻微膨胀让实例闭合
    # kernel = np.ones((3,3), np.uint8)
    # binary = cv2.dilate(binary, kernel, iterations=1)
    
    # 4. 连通域分析 → 每个连通域一个实例ID
    labels = measure.label(binary, connectivity=CONNECTIVITY, background=0)
    labels = labels.astype(np.int32)
    
    # 5. 过滤过小区域（噪点）
    if MIN_AREA > 0:
        regions = measure.regionprops(labels)
        for region in regions:
            if region.area < MIN_AREA:
                labels[labels == region.label] = 0
        
        # 重新连续编号 (1, 2, 3...)
        unique = np.unique(labels)
        unique = unique[unique != 0]
        inst_map = np.zeros_like(labels)
        for new_id, old_id in enumerate(unique, start=1):
            inst_map[labels == old_id] = new_id
    else:
        inst_map = labels
    
    # 6. type_map: 所有前景默认为类别 1
    # 如果你知道线体对应什么类别（如上皮=1），就填对应的数字
    type_map = (inst_map > 0).astype(np.int32) * 1
    
    return inst_map, type_map


# ================= 批量执行 =================
bmp_files = sorted(glob(os.path.join(INPUT_DIR, "*.bmp")) + 
                   glob(os.path.join(INPUT_DIR, "*.BMP")))

print(f"共找到 {len(bmp_files)} 个 BMP 文件")
print(f"处理策略: 非黑即前景 → 连通域分析 → 生成 inst_map + type_map\n")

for bmp_path in tqdm(bmp_files, desc="转换中"):
    basename = os.path.splitext(os.path.basename(bmp_path))[0]
    out_path = os.path.join(OUTPUT_DIR, f"{basename}.mat")
    
    try:
        inst_map, type_map = process_bmp(bmp_path)
        
        sio.savemat(
            out_path,
            {"inst_map": inst_map, "type_map": type_map},
            do_compression=True,
            format='5'
        )
        
        # 打印统计（调试用，可注释）
        n_inst = inst_map.max()
        tqdm.write(f"[OK] {basename}: 实例数={n_inst}")
        
    except Exception as e:
        tqdm.write(f"[FAIL] {basename}: {e}")

print(f"\n全部完成！输出目录: {OUTPUT_DIR}")