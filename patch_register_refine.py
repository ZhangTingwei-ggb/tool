#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HE/IHC patch 级配准细化（SIFT / ECC / 自动）。

用途
----
wsireg 已经做了全片刚体/非刚性配准后，再对每个 1000x1000 patch 做一次
局部细化。支持两种方法：

1. SIFT + FLANN + Lowe ratio + RANSAC 仿射
2. ECC（平移/欧氏/仿射）——对 HE/IHC 这种跨染色图像通常比 SIFT 稳

auto 模式先试 SIFT；SIFT 内点不够或变换超出先验范围时自动回退 ECC。
所有结果都会做 QC：NCC 是否提升、平移/旋转/缩放是否在允许范围内。
不满足条件的 patch 会标记 rejected，并保留原图（identity）。

重要
----
HE 与 IHC 是不同染色、通常是连续切片，raw RGB 上的 SIFT 描述子
经常找不到可靠对应点。本脚本不会强行接受低质量 SIFT 结果；如果
SIFT 失败，请用 --method ecc 或 --method auto。

目录约定
--------
HE:  <slide>_he_tile_cx..._cy..._1000_m50_mpp0.5_<tag>.tif
IHC: <slide>_he_tile_cx..._cy..._1000_m50_mpp0.5_IHC_tile_<stain>_<tag>.tif

也可以用 --manifest 指定 csv（两列 he,ihc）。

常用命令
--------
# 先看会处理哪些 patch
.venv/bin/python patch_register_refine.py \
  --he-dir  /path/image/he \
  --ihc-dir /path/image/ihc \
  --out-dir /path/image/patch_refine \
  --tag rigid --stain KI67 --dry-run

# 推荐：自动（SIFT 失败则 ECC），只接受 NCC 有提升的 patch
.venv/bin/python patch_register_refine.py \
  --he-dir  /path/image/he \
  --ihc-dir /path/image/ihc \
  --out-dir /path/image/patch_refine \
  --tag rigid --stain KI67 --method auto \
  --save-warped

# 只跑 SIFT，看看在你数据上到底能匹配多少
.venv/bin/python patch_register_refine.py ... --method sift

# 同时把 IHC 的 GeoJSON 坐标也变换到 HE
.venv/bin/python patch_register_refine.py ... \
  --ihc-geo-dir /path/image/ihc_geo \
  --out-geo-dir /path/image/patch_refine/ihc_geo_warped
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib
import re
import shutil
import sys
import time
from dataclasses import dataclass, asdict
from typing import Any

import cv2
import numpy as np
import tifffile


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def imread_rgb(path: str | os.PathLike) -> np.ndarray:
    """读成 uint8 RGB；兼容灰度、RGBA、16-bit。"""
    arr = tifffile.imread(str(path))
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3:
        if arr.shape[0] in (1, 3, 4) and arr.shape[-1] not in (1, 3, 4):
            # 少数 TIFF 是 CHW
            arr = np.moveaxis(arr, 0, -1)
        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 3, axis=2)
        elif arr.shape[-1] == 4:
            arr = arr[..., :3]
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.integer):
            # 16-bit 等按分位数拉伸
            lo, hi = np.percentile(arr, 0.5), np.percentile(arr, 99.5)
            arr = np.clip((arr.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1) * 255.0
        else:
            arr = np.clip(arr, 0, 1) * 255.0
        arr = arr.astype(np.uint8)
    return np.ascontiguousarray(arr)


def imwrite_rgb(path: str | os.PathLike, img: np.ndarray) -> None:
    pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(str(path), img, photometric="rgb")


def gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def tissue_mask(img: np.ndarray, threshold: int = 230,
                open_k: int = 5, close_k: int = 15) -> np.ndarray:
    """白色背景 = 0，组织 = 255。"""
    g = gray(img)
    m = (g < int(threshold)).astype(np.uint8) * 255
    if open_k > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN,
                             np.ones((open_k, open_k), np.uint8))
    if close_k > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                             np.ones((close_k, close_k), np.uint8))
    return m


def ncc(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """归一化互相关，越大越对齐。"""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if mask is not None:
        sel = mask > 0
        if sel.sum() < 100:
            return float("nan")
        a = a[sel]
        b = b[sel]
    else:
        a = a.ravel()
        b = b.ravel()
    a = a - a.mean()
    b = b - b.mean()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum())) + 1e-8
    return float((a * b).sum() / den)


def affine_scale_rot(M: np.ndarray) -> tuple[float, float]:
    """返回 (平均缩放, 旋转角度)。M 为 2x3 或 3x3。"""
    M = np.asarray(M, dtype=np.float64)
    if M.shape == (3, 3):
        M = M[:2]
    sx = math.hypot(M[0, 0], M[1, 0])
    sy = math.hypot(M[0, 1], M[1, 1])
    rot = math.degrees(math.atan2(M[1, 0], M[0, 0]))
    return (sx + sy) / 2.0, rot


def affine_shift(M: np.ndarray) -> float:
    M = np.asarray(M, dtype=np.float64)
    if M.shape == (3, 3):
        M = M[:2]
    return float(math.hypot(M[0, 2], M[1, 2]))


def invert_affine(M: np.ndarray) -> np.ndarray:
    """2x3 -> 2x3 逆变换。"""
    M = np.asarray(M, dtype=np.float64)
    if M.shape == (3, 3):
        M = M[:2]
    A = M[:, :2]
    t = M[:, 2:3]
    Ainv = np.linalg.inv(A)
    return np.hstack([Ainv, -Ainv @ t]).astype(np.float64)


def scale_affine_to_work(M_full: np.ndarray, work_scale: float) -> np.ndarray:
    """全分辨率 -> 工作分辨率。

    work = s * full，所以 M_work = S * M_full * S^-1。
    对 2x3 仿射来说，线性部分不变，平移乘以 s。
    """
    M = np.asarray(M_full, dtype=np.float64).copy()
    if M.shape == (3, 3):
        M = M[:2]
    M[:, 2] *= work_scale
    return M


def scale_affine_to_full(M_work: np.ndarray, work_scale: float) -> np.ndarray:
    """工作分辨率 -> 全分辨率。"""
    M = np.asarray(M_work, dtype=np.float64).copy()
    if M.shape == (3, 3):
        M = M[:2]
    M[:, 2] /= work_scale
    return M


def apply_affine_points(xy: np.ndarray, M: np.ndarray) -> np.ndarray:
    """xy: Nx2 -> Nx2，M 为 IHC->HE 的 2x3。"""
    M = np.asarray(M, dtype=np.float64)
    if M.shape == (3, 3):
        M = M[:2]
    xy = np.asarray(xy, dtype=np.float64)
    return xy @ M[:, :2].T + M[:, 2]


def transform_ok(M: np.ndarray, max_shift: float, max_rot: float,
                 min_scale: float, max_scale: float) -> tuple[bool, str]:
    shift = affine_shift(M)
    scale, rot = affine_scale_rot(M)
    reasons = []
    if shift > max_shift:
        reasons.append(f"shift {shift:.1f}>{max_shift:g}")
    if abs(rot) > max_rot:
        reasons.append(f"rot {rot:.1f}>{max_rot:g}")
    if not (min_scale <= scale <= max_scale):
        reasons.append(f"scale {scale:.3f} not in [{min_scale:g},{max_scale:g}]")
    return (len(reasons) == 0), "; ".join(reasons)


# ---------------------------------------------------------------------------
# 预处理
# ---------------------------------------------------------------------------
# Ruifrok & Johnston 标准 H&E 染色向量
STAIN_HE = np.array([
    [0.650, 0.704, 0.286],
    [0.072, 0.990, 0.105],
    [0.268, 0.570, 0.776],
], dtype=np.float64)
STAIN_IHC = np.array([
    [0.650, 0.704, 0.286],   # hematoxylin
    [0.268, 0.570, 0.776],   # DAB
    [0.072, 0.990, 0.105],   # 残余/背景
], dtype=np.float64)


def hematoxylin_channel(img: np.ndarray, kind: str) -> np.ndarray:
    rgb = img.astype(np.float64) / 255.0
    od = -np.log10(np.clip(rgb, 1e-6, 1.0))
    M = STAIN_HE if kind == "he" else STAIN_IHC
    C = od.reshape(-1, 3) @ np.linalg.inv(M)
    c = C[:, 0].reshape(img.shape[:2])
    lo, hi = np.percentile(c, 1), np.percentile(c, 99)
    c = np.clip((c - lo) / max(hi - lo, 1e-6), 0, 1) * 255.0
    return c.astype(np.uint8)


def prepare(img: np.ndarray, kind: str, mode: str, blur_sigma: float) -> np.ndarray:
    """kind: he/ihc；mode: gray/clahe/hema/od/blur/tissue。"""
    if mode == "gray":
        g = gray(img)
    elif mode == "clahe":
        g = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray(img))
    elif mode == "hema":
        g = hematoxylin_channel(img, kind)
    elif mode == "od":
        rgb = img.astype(np.float64) / 255.0
        od = -np.log10(np.clip(rgb, 1e-6, 1.0))
        g = od.mean(axis=2)
        lo, hi = np.percentile(g, 1), np.percentile(g, 99)
        g = (np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    elif mode == "tissue":
        m = tissue_mask(img)
        g = cv2.bitwise_and(gray(img), m)
    elif mode == "blur":
        g = gray(img)
    else:
        raise ValueError(f"未知 --prep: {mode}")
    if blur_sigma and blur_sigma > 0:
        g = cv2.GaussianBlur(g, (0, 0), float(blur_sigma))
    return g


def resize_to(img: np.ndarray, scale: float, interp: int) -> np.ndarray:
    if abs(scale - 1.0) < 1e-9:
        return img
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp)


# ---------------------------------------------------------------------------
# SIFT
# ---------------------------------------------------------------------------
@dataclass
class MatchResult:
    M: np.ndarray | None = None          # IHC -> HE，全分辨率
    method: str = ""
    n_kp_he: int = 0
    n_kp_ihc: int = 0
    n_good: int = 0
    n_inliers: int = 0
    inlier_ratio: float = 0.0
    median_residual: float = float("nan")
    ecc_cc: float = float("nan")
    reason: str = ""
    matches_img: np.ndarray | None = None


def sift_match(he_work: np.ndarray, ihc_work: np.ndarray,
               he_mask_work: np.ndarray | None,
               ihc_mask_work: np.ndarray | None,
               args) -> MatchResult:
    res = MatchResult(method="sift")
    sift = cv2.SIFT_create(
        nfeatures=0,
        contrastThreshold=float(args.sift_contrast),
        edgeThreshold=int(args.sift_edge),
        sigma=1.6,
        nOctaveLayers=3,
    )
    kp1, des1 = sift.detectAndCompute(he_work, he_mask_work)
    kp2, des2 = sift.detectAndCompute(ihc_work, ihc_mask_work)
    res.n_kp_he = len(kp1) if kp1 else 0
    res.n_kp_ihc = len(kp2) if kp2 else 0
    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        res.reason = "SIFT 关键点/描述子不足"
        return res

    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(des1, des2, k=2)
    good = [m for m, n in knn if m.distance < float(args.ratio) * n.distance]
    res.n_good = len(good)
    if len(good) < 4:
        res.reason = f"Lowe ratio 后仅 {len(good)} 对匹配"
        return res

    # 先验：HE/IHC patch 已经大致对齐，关键点尺度/方向不应差太多
    filtered = []
    for m in good:
        a = kp1[m.queryIdx]
        b = kp2[m.trainIdx]
        ds = (b.size + 1e-8) / (a.size + 1e-8)
        da = (b.angle - a.angle + 180.0) % 360.0 - 180.0
        if (args.match_scale_min <= ds <= args.match_scale_max
                and abs(da) <= args.match_angle_tol):
            filtered.append(m)
    if len(filtered) >= 4:
        good = filtered
    res.n_good = len(good)
    if len(good) < 4:
        res.reason = f"尺度/方向先验后仅 {len(good)} 对匹配"
        return res

    src = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)  # IHC
    dst = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)  # HE
    M_work, inliers = cv2.estimateAffinePartial2D(
        src, dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=float(args.ransac_thresh),
        maxIters=5000,
        confidence=0.999,
        refineIters=10,
    )
    if M_work is None or inliers is None:
        res.reason = "RANSAC 估计失败"
        return res

    inl = inliers.ravel().astype(bool)
    res.n_inliers = int(inl.sum())
    res.inlier_ratio = res.n_inliers / max(1, len(good))
    if res.n_inliers >= 3:
        pred = cv2.transform(src, M_work).reshape(-1, 2)
        err = np.linalg.norm(pred - dst.reshape(-1, 2), axis=1)[inl]
        res.median_residual = float(np.median(err)) / max(args.work_scale, 1e-8)
    res.M = scale_affine_to_full(M_work, args.work_scale)
    res.matches_img = cv2.drawMatches(
        he_work, kp1, ihc_work, kp2, good[:200], None,
        matchColor=(0, 255, 0), singlePointColor=(255, 0, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    return res


# ---------------------------------------------------------------------------
# ECC
# ---------------------------------------------------------------------------
def ecc_match(he_work: np.ndarray, ihc_work: np.ndarray,
              he_mask_work: np.ndarray | None,
              ihc_mask_work: np.ndarray | None,
              args) -> MatchResult:
    res = MatchResult(method="ecc")
    # ECC 需要 float32 且大致在 [0,1]
    a = he_work.astype(np.float32)
    b = ihc_work.astype(np.float32)
    a = (a - a.min()) / max(a.max() - a.min(), 1e-6)
    b = (b - b.min()) / max(b.max() - b.min(), 1e-6)

    # ECC 对细胞级纹理很敏感；HE/IHC 的细胞纹理并不可比，
    # 所以默认再做强低通，只保留组织级结构（腺体、脂肪空泡、边界）。
    if args.ecc_blur_sigma and args.ecc_blur_sigma > 0:
        sig = max(0.5, float(args.ecc_blur_sigma) * float(args.work_scale))
        a = cv2.GaussianBlur(a, (0, 0), sig)
        b = cv2.GaussianBlur(b, (0, 0), sig)

    # 只使用两边都有的组织区域（默认不用 mask，mask 容易把 ECC 拉偏）
    mask = None
    if (args.ecc_use_mask and he_mask_work is not None
            and ihc_mask_work is not None):
        mask = cv2.bitwise_and(he_mask_work, ihc_mask_work)
        mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
        if mask.sum() < 1000:
            mask = None

    motion = {
        "translation": cv2.MOTION_TRANSLATION,
        "euclidean": cv2.MOTION_EUCLIDEAN,
        "affine": cv2.MOTION_AFFINE,
    }[args.ecc_motion]

    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                int(args.ecc_iters), float(args.ecc_eps))
    try:
        cc, warp = cv2.findTransformECC(
            a, b, warp, motion, criteria, mask, int(args.ecc_gauss)
        )
    except cv2.error as ex:
        res.reason = f"ECC 失败: {str(ex).splitlines()[0][:120]}"
        return res

    res.ecc_cc = float(cc)
    if not np.isfinite(cc):
        res.reason = "ECC 返回非有限值"
        return res

    # OpenCV 的 warp 是 HE(template) -> IHC(input)；
    # 求逆得到 IHC -> HE，和 SIFT 的方向保持一致。
    M_he_to_ihc_work = warp.astype(np.float64)
    M_ihc_to_he_work = invert_affine(M_he_to_ihc_work)
    res.M = scale_affine_to_full(M_ihc_to_he_work, args.work_scale)
    return res


# ---------------------------------------------------------------------------
# 局部非刚性细化（grid ECC + 平滑位移场）
# ---------------------------------------------------------------------------
def _lowpass_work(img: np.ndarray, kind: str, args) -> np.ndarray:
    w = resize_to(img, args.work_scale, cv2.INTER_AREA)
    return prepare(w, kind, "blur", args.ecc_blur_sigma * args.work_scale)


def local_ecc_refine(he_img: np.ndarray, ihc_global: np.ndarray,
                     args, he_mask_work: np.ndarray | None = None,
                     ihc_mask_work: np.ndarray | None = None) -> dict[str, Any]:
    """在全局 ECC 之后，用局部块 ECC 估一个平滑位移场。

    返回的 dx/dy 是工作分辨率下的位移；warp 时用 map = x - dx。
    位移场方向与全局矩阵一致：IHC -> HE。
    """
    scale = float(args.work_scale)
    a = _lowpass_work(he_img, "he", args)
    b = _lowpass_work(ihc_global, "ihc", args)
    h, w = a.shape[:2]

    block = max(32, int(round(float(args.local_block) * scale)))
    step = max(16, int(round(float(args.local_step) * scale)))
    max_shift = float(args.local_max_shift) * scale

    rows = []
    for y0 in range(0, max(1, h - block + 1), step):
        for x0 in range(0, max(1, w - block + 1), step):
            x1 = min(x0 + block, w)
            y1 = min(y0 + block, h)
            x0b = max(0, x1 - block)
            y0b = max(0, y1 - block)
            ta = a[y0b:y1, x0b:x1]
            tb = b[y0b:y1, x0b:x1]
            if ta.std() < 0.01 or tb.std() < 0.01:
                continue
            warp = np.eye(2, 3, dtype=np.float32)
            try:
                cc, warp = cv2.findTransformECC(
                    ta, tb, warp, cv2.MOTION_TRANSLATION,
                    (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                     int(args.local_iters), 1e-5),
                    None, 5,
                )
            except cv2.error:
                continue
            # warp 是 HE -> IHC；求逆得到 IHC -> HE 的局部残差
            Mh = invert_affine(warp.astype(np.float64))
            tx, ty = float(Mh[0, 2]), float(Mh[1, 2])
            if abs(tx) > max_shift or abs(ty) > max_shift:
                continue
            if cc < args.local_min_cc:
                continue
            cx = (x0b + x1) / 2.0
            cy = (y0b + y1) / 2.0
            rows.append((cx, cy, float(cc), tx, ty))

    if len(rows) < 4:
        return {
            "ok": False, "reason": f"局部块太少（{len(rows)} < 4）",
            "ihc_warped": None, "dx": None, "dy": None,
            "n_blocks": len(rows),
        }

    pts = np.array([[r[0], r[1]] for r in rows], dtype=np.float64)
    vals_x = np.array([r[3] for r in rows], dtype=np.float64)
    vals_y = np.array([r[4] for r in rows], dtype=np.float64)
    ccs = np.array([r[2] for r in rows], dtype=np.float64)

    gx, gy = np.meshgrid(np.arange(w, dtype=np.float64),
                         np.arange(h, dtype=np.float64))
    try:
        from scipy.interpolate import griddata
        dx = griddata(pts, vals_x, (gx, gy), method="linear")
        dy = griddata(pts, vals_y, (gx, gy), method="linear")
        nan = np.isnan(dx) | np.isnan(dy)
        if nan.any():
            dxn = griddata(pts, vals_x, (gx, gy), method="nearest")
            dyn = griddata(pts, vals_y, (gx, gy), method="nearest")
            dx[nan] = dxn[nan]
            dy[nan] = dyn[nan]
    except Exception:
        # 没有 scipy 时：用规则粗网格 + 双三次插值兜底
        nx = max(2, int(round((w - 1) / max(1, step))) + 1)
        ny = max(2, int(round((h - 1) / max(1, step))) + 1)
        gx0 = np.zeros((ny, nx), dtype=np.float32)
        gy0 = np.zeros((ny, nx), dtype=np.float32)
        for cx, cy, _, tx, ty in rows:
            ix = int(round(cx / max(1, step)))
            iy = int(round(cy / max(1, step)))
            ix = min(max(ix, 0), nx - 1)
            iy = min(max(iy, 0), ny - 1)
            gx0[iy, ix] = tx
            gy0[iy, ix] = ty
        dx = cv2.resize(gx0, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float64)
        dy = cv2.resize(gy0, (w, h), interpolation=cv2.INTER_CUBIC).astype(np.float64)

    sig = (float(args.local_sigma) * scale
           if args.local_sigma and args.local_sigma > 0
           else max(2.0, block / 6.0))
    dx = cv2.GaussianBlur(dx.astype(np.float32), (0, 0), sig)
    dy = cv2.GaussianBlur(dy.astype(np.float32), (0, 0), sig)

    # 应用到全分辨率
    H, W = ihc_global.shape[:2]
    dxf = cv2.resize(dx, (W, H), interpolation=cv2.INTER_CUBIC) / scale
    dyf = cv2.resize(dy, (W, H), interpolation=cv2.INTER_CUBIC) / scale
    gxf, gyf = np.meshgrid(np.arange(W, dtype=np.float32),
                           np.arange(H, dtype=np.float32))
    # 注意符号：点要移动到 p + d，remap 要采样 x - d
    map_x = gxf - dxf.astype(np.float32)
    map_y = gyf - dyf.astype(np.float32)
    ihc_local = cv2.remap(
        ihc_global, map_x, map_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
    )

    # NCC：用同样的低通图和 mask 比较 global vs local
    al = _lowpass_work(he_img, "he", args)
    bl = _lowpass_work(ihc_local, "ihc", args)
    mask = None
    if he_mask_work is not None and ihc_mask_work is not None:
        mask = cv2.bitwise_and(he_mask_work, ihc_mask_work)
        mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
        if mask.sum() < 1000:
            mask = None
    n_before = ncc(al, b, mask)
    n_after = ncc(al, bl, mask)

    return {
        "ok": True,
        "ihc_warped": ihc_local,
        "dx": dx, "dy": dy, "work_scale": scale,
        "n_blocks": len(rows),
        "cc_med": float(np.median(ccs)),
        "cc_min": float(np.min(ccs)),
        "max_shift": float(max(np.abs(dx).max(), np.abs(dy).max()) / scale),
        "ncc_before": n_before,
        "ncc_after": n_after,
        "gain": n_after - n_before,
    }


# ---------------------------------------------------------------------------
# 评估 / QC
# ---------------------------------------------------------------------------
def evaluate_transform(he_work: np.ndarray, ihc_work: np.ndarray,
                       M_ihc_to_he_full: np.ndarray,
                       work_scale: float,
                       he_mask_work: np.ndarray | None,
                       ihc_mask_work: np.ndarray | None) -> dict[str, Any]:
    """在低分辨率模糊灰度图上评估变换前后的 NCC。"""
    # 再模糊一次，避免细胞级纹理主导
    a = cv2.GaussianBlur(he_work, (0, 0), max(1.0, 3.0 * work_scale))
    b = cv2.GaussianBlur(ihc_work, (0, 0), max(1.0, 3.0 * work_scale))
    mask = None
    if he_mask_work is not None and ihc_mask_work is not None:
        mask = cv2.bitwise_and(he_mask_work, ihc_mask_work)
        mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
        if mask.sum() < 1000:
            mask = None
    M_work = scale_affine_to_work(M_ihc_to_he_full, work_scale)
    h, w = a.shape[:2]
    bw = cv2.warpAffine(
        b, M_work.astype(np.float32), (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )

    # warp 后边缘会出现黑边。NCC 必须只在“两边都有效”的像素上算，
    # 否则一个几像素的平移就会把全局 NCC 从 0.7 拉到 0.5，完全是黑边造成的。
    ones = np.ones((h, w), np.uint8) * 255
    valid = cv2.warpAffine(
        ones, M_work.astype(np.float32), (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    eval_mask = valid if mask is None else cv2.bitwise_and(mask, valid)
    if eval_mask.sum() < 1000:
        # 兜底：去掉 10% 边缘
        eval_mask = np.zeros((h, w), np.uint8)
        m = max(1, int(round(min(h, w) * 0.10)))
        eval_mask[m:h - m, m:w - m] = 255
        if mask is not None:
            eval_mask = cv2.bitwise_and(eval_mask, mask)
        if eval_mask.sum() < 1000:
            eval_mask = None

    n0 = ncc(a, b, eval_mask)
    n1 = ncc(a, bw, eval_mask)
    return {
        "ncc_before": n0,
        "ncc_after": n1,
        "ncc_gain": (n1 - n0) if np.isfinite(n0) and np.isfinite(n1) else float("nan"),
        "warped_work": bw,
        "he_eval": a,
        "eval_mask": eval_mask,
    }


def make_qc_image(he_img: np.ndarray, ihc_img: np.ndarray,
                  ihc_warped: np.ndarray,
                  info: dict[str, Any], out_path: str) -> None:
    target = 520
    def fit(img):
        return cv2.resize(img, (target, target), interpolation=cv2.INTER_AREA)
    def overlay(a, b):
        g1 = cv2.cvtColor(fit(a), cv2.COLOR_RGB2GRAY)
        g2 = cv2.cvtColor(fit(b), cv2.COLOR_RGB2GRAY)
        o = np.zeros((target, target, 3), np.uint8)
        o[..., 0] = g1      # R
        o[..., 1] = g2      # G
        return o
    he_s = fit(he_img)
    ih_before_s = fit(ihc_img)
    ih_after_s = fit(ihc_warped)
    panels = [
        he_s,
        ih_before_s,
        overlay(he_img, ihc_img),
        ih_after_s,
        overlay(he_img, ihc_warped),
    ]
    canvas = np.full((target + 76, target * 5 + 32, 3), 255, np.uint8)
    for i, p in enumerate(panels):
        x = i * target + i * 8
        canvas[70:70 + target, x:x + target] = p
    labels = ["HE", "IHC before", "overlay before: HE=R, IHC=G",
              "IHC warped", "overlay warped: HE=R, IHC=G"]
    for i, s in enumerate(labels):
        cv2.putText(canvas, s, (i * target + i * 8 + 8, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 0, 0), 1, cv2.LINE_AA)
    status = info.get("status", "")
    color = (0, 120, 0) if status == "accepted" else (0, 0, 180)
    line1 = (f"{status} | {info.get('method','')} | "
             f"shift={info.get('shift_px', float('nan')):.1f}px "
             f"rot={info.get('rotation_deg', float('nan')):.2f}deg "
             f"scale={info.get('scale', float('nan')):.4f}")
    if info.get("method") == "sift":
        line2 = (f"SIFT inliers={info.get('n_inliers', 0)}/{info.get('n_good', 0)} "
                 f"res={info.get('median_residual', float('nan')):.2f}px "
                 f"NCC {info.get('ncc_before', float('nan')):.3f}->"
                 f"{info.get('ncc_after', float('nan')):.3f}")
    elif info.get("method") == "ecc":
        line2 = (f"ECC cc={info.get('ecc_cc', float('nan')):.3f} "
                 f"NCC {info.get('ncc_before', float('nan')):.3f}->"
                 f"{info.get('ncc_after', float('nan')):.3f}")
    else:
        line2 = (f"NCC {info.get('ncc_before', float('nan')):.3f}->"
                 f"{info.get('ncc_after', float('nan')):.3f}")
    cv2.putText(canvas, line1, (8, 50), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, color, 1, cv2.LINE_AA)
    cv2.putText(canvas, line2, (8, 68), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (30, 30, 30), 1, cv2.LINE_AA)
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))


# ---------------------------------------------------------------------------
# GeoJSON
# ---------------------------------------------------------------------------
def _sample_local_field(dx: np.ndarray, dy: np.ndarray,
                        x: float, y: float, scale: float) -> tuple[float, float]:
    """在局部位移场上双线性采样。x/y 是全分辨率坐标，返回值也是全分辨率。"""
    h, w = dx.shape
    xw = x * scale
    yw = y * scale
    if xw < 0 or yw < 0 or xw > w - 1 or yw > h - 1:
        return 0.0, 0.0
    x0 = int(math.floor(xw))
    y0 = int(math.floor(yw))
    x1 = min(x0 + 1, w - 1)
    y1 = min(y0 + 1, h - 1)
    fx = xw - x0
    fy = yw - y0
    vx = (dx[y0, x0] * (1 - fx) * (1 - fy)
          + dx[y0, x1] * fx * (1 - fy)
          + dx[y1, x0] * (1 - fx) * fy
          + dx[y1, x1] * fx * fy)
    vy = (dy[y0, x0] * (1 - fx) * (1 - fy)
          + dy[y0, x1] * fx * (1 - fy)
          + dy[y1, x0] * (1 - fx) * fy
          + dy[y1, x1] * fx * fy)
    return float(vx) / scale, float(vy) / scale


def _warp_xy(xy, M, field=None):
    if not isinstance(xy, (list, tuple)) or len(xy) == 0:
        return xy
    # 注意：Polygon 的 coordinates 是 [ring]，只有一个 ring 时 len==1，
    # 不能因为 len<2 就直接返回，否则单环多边形不会被变换。
    if len(xy) >= 2 and all(isinstance(v, (int, float)) for v in xy[:2]):
        p = apply_affine_points(np.asarray(xy[:2], dtype=np.float64)[None, :], M)[0]
        if field is not None:
            dx, dy, scale = field
            lx, ly = _sample_local_field(dx, dy, float(p[0]), float(p[1]), scale)
            p[0] += lx
            p[1] += ly
        return [round(float(p[0]), 3), round(float(p[1]), 3)]
    return [_warp_xy(v, M, field) for v in xy]


def warp_geojson(in_path: str | os.PathLike, out_path: str | os.PathLike,
                 M: np.ndarray, field=None) -> int:
    with open(in_path, encoding="utf-8") as f:
        data = json.load(f)
    feats = data.get("features", [])
    for feat in feats:
        geom = feat.get("geometry")
        if not geom:
            continue
        t = geom.get("type")
        c = geom.get("coordinates")
        if t in ("Point", "LineString", "MultiPoint", "Polygon", "MultiLineString",
                 "MultiPolygon"):
            geom["coordinates"] = _warp_xy(c, M, field)
        elif t == "GeometryCollection":
            for g in geom.get("geometries", []):
                if g and "coordinates" in g:
                    g["coordinates"] = _warp_xy(g["coordinates"], M, field)
    pathlib.Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))
    return len(feats)


# ---------------------------------------------------------------------------
# 文件配对
# ---------------------------------------------------------------------------
def strip_ext(p: pathlib.Path) -> str:
    return p.stem


# 前缀最后的 -1/-2/-3/-4 对应 IHC 标记
MARKER_BY_LAST = {"1": "HER2", "2": "ER", "3": "KI67", "4": "PR"}


def tag_of(name: str, tag: str | None) -> str | None:
    if tag and tag != "auto":
        return tag
    m = re.search(r"_(norigid|nonrigid|rigid)$", name)
    return m.group(1) if m else None


def remove_tag(stem: str, tag: str | None = None) -> str:
    """去掉文件名末尾的 _norigid/_nonrigid/_rigid。"""
    t = tag_of(stem, tag)
    if t and stem.endswith(f"_{t}"):
        return stem[: -(len(t) + 1)]
    return stem


def split_he_stem(stem: str, tag: str | None = None) -> tuple[str, str]:
    """返回 (prefix, tile_part)。

    2615446-1_he_tile_cx..._mpp0.5_norigid
      -> ("2615446-1", "he_tile_cx..._mpp0.5")
    he_tile_cx..._mpp0.5_norigid
      -> ("", "he_tile_cx..._mpp0.5")
    """
    base = remove_tag(stem, tag)
    m = re.match(r"^(?P<prefix>.+?)_(?P<tile>he_tile_.*)$", base)
    if m:
        return m.group("prefix"), m.group("tile")
    return "", base


def marker_for_prefix(prefix: str, fallback: str = "KI67") -> str:
    """2615446-1 -> HER2, -2 -> ER, -3 -> KI67, -4 -> PR。"""
    m = re.search(r"-(\d)$", prefix or "")
    if m:
        return MARKER_BY_LAST.get(m.group(1), fallback)
    return fallback


def standard_stem(he_path: pathlib.Path, tag: str | None,
                  fallback_prefix: str = "",
                  fallback_marker: str = "KI67") -> tuple[str, str, str]:
    """返回 (base_stem, prefix, marker)。

    base_stem 是输出文件名的主体，不带 _norigid/_rigid，也不带 IHC 名字：
      2615446-3_he_tile_cx..._mpp0.5
    """
    prefix, tile = split_he_stem(he_path.stem, tag)
    if not prefix:
        prefix = fallback_prefix or ""
    base = f"{prefix}_{tile}" if prefix else tile
    marker = marker_for_prefix(prefix or base, fallback_marker)
    return base, prefix, marker


def find_ihc_path(he_path: pathlib.Path, ihc_dir: pathlib.Path,
                  tag: str | None, stain: str) -> pathlib.Path | None:
    stem = strip_ext(he_path)
    t = tag_of(stem, tag)
    base = stem[: -(len(t) + 1)] if t else stem
    suffix = f"_{t}" if t else ""

    # 先按标准命名试
    for name in (
        f"{base}_IHC_tile_{stain}{suffix}.tif",
        f"{base}_IHC_{stain}{suffix}.tif",
        f"{base}_IHC_tile{suffix}.tif",
    ):
        cand = ihc_dir / name
        if cand.is_file():
            return cand

    # 兜底：按 cx/cy 搜索。优先同 tag、同 stain。
    m = re.search(r"_he_tile_(cx\d+_cy\d+)", stem)
    if not m:
        return None
    coord = m.group(1)
    cands = sorted(ihc_dir.glob(f"*{coord}*.tif"))

    def tagged(p: pathlib.Path) -> bool:
        return (not t) or p.stem.endswith(f"_{t}")

    for p in cands:
        if tagged(p) and (
                f"_IHC_tile_{stain}_" in p.name
                or f"_IHC_{stain}_" in p.name
                or p.stem.endswith(f"_IHC_tile_{stain}")
                or p.stem.endswith(f"_IHC_{stain}")):
            return p
    for p in cands:
        if tagged(p):
            return p
    return None


def _resolve_with_tag(args, tag: str | None) -> list[tuple[pathlib.Path, pathlib.Path]]:
    he_dir = pathlib.Path(args.he_dir)
    ihc_dir = pathlib.Path(args.ihc_dir)
    pairs = []
    for he_path in sorted(he_dir.glob(args.he_glob)):
        if tag and tag != "auto" and not he_path.stem.endswith(f"_{tag}"):
            continue
        # 按 HE 前缀推断 marker：-1=HER2, -2=ER, -3=KI67, -4=PR
        actual_tag = tag_of(he_path.stem, None)
        _, _, inferred_marker = standard_stem(
            he_path, actual_tag, getattr(args, "prefix", "") or "",
            getattr(args, "marker", None) or args.stain,
        )
        stain = getattr(args, "marker", None) or inferred_marker
        ihc_path = find_ihc_path(he_path, ihc_dir, tag, stain)
        if ihc_path is None:
            # 再退一步：用命令里给的 stain
            ihc_path = find_ihc_path(he_path, ihc_dir, tag, args.stain)
        if ihc_path is None:
            print(f"[WARN] 找不到 IHC 配对: {he_path.name}", file=sys.stderr)
            continue
        pairs.append((he_path, ihc_path))
    return pairs


def resolve_pairs(args) -> list[tuple[pathlib.Path, pathlib.Path]]:
    if args.manifest:
        pairs = []
        with open(args.manifest, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                pairs.append((pathlib.Path(row["he"]), pathlib.Path(row["ihc"])))
        return pairs

    pairs = _resolve_with_tag(args, args.tag)
    if not pairs and args.tag and args.tag != "auto":
        # 常见情况：目录里是 _norigid，但命令里写了 --tag rigid。
        # 不直接报空，自动按文件名里的 tag 再试一次。
        print(
            f"[WARN] --tag {args.tag} 没有找到配对，自动改用文件名里的 tag",
            file=sys.stderr,
        )
        pairs = _resolve_with_tag(args, None)
    return pairs


# ---------------------------------------------------------------------------
# GeoJSON 查找
# ---------------------------------------------------------------------------
def _candidate_geo_dirs(user_dir: str | None, patch_dir: pathlib.Path,
                        kind: str) -> list[pathlib.Path]:
    """kind: he/ihc。依次尝试用户目录、同级 *_geo、*_geo_all。"""
    dirs: list[pathlib.Path] = []
    if user_dir:
        dirs.append(pathlib.Path(user_dir))
    parent = patch_dir.parent
    for name in (f"{kind}_geo", f"{kind}_geo_all"):
        d = parent / name
        if d.is_dir():
            dirs.append(d)
    d = patch_dir / f"{kind}_geo"
    if d.is_dir():
        dirs.append(d)
    # 去重
    out = []
    seen = set()
    for d in dirs:
        key = str(d.resolve())
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def find_geo_file(geo_dirs: list[pathlib.Path], base_stem: str,
                  kind: str, tag: str | None, marker: str) -> pathlib.Path | None:
    """在候选目录里找 HE/IHC 的 GeoJSON。

    kind=he : 2615446-3_he_tile..._mpp0.5_HE[_tag].geojson
    kind=ihc: 2615446-3_he_tile..._mpp0.5_IHC_KI67[_tag].geojson
    """
    if kind == "he":
        names = [f"{base_stem}_HE.geojson"]
        if tag and tag != "auto":
            names.append(f"{base_stem}_HE_{tag}.geojson")
    else:
        names = [
            f"{base_stem}_IHC_{marker}.geojson",
            f"{base_stem}_IHC_tile_{marker}.geojson",
        ]
        if tag and tag != "auto":
            names += [
                f"{base_stem}_IHC_{marker}_{tag}.geojson",
                f"{base_stem}_IHC_tile_{marker}_{tag}.geojson",
            ]
    for d in geo_dirs:
        for name in names:
            p = d / name
            if p.is_file():
                return p
    # 兜底：按坐标搜索。先按 tag 过滤，避免把 _rigid 的 GeoJSON
    # 配到 _norigid 的图像上。
    m = re.search(r"(cx\d+_cy\d+)", base_stem)
    if not m:
        return None
    coord = m.group(1)
    candidates = []
    for d in geo_dirs:
        candidates += list(d.glob(f"*{coord}*.geojson"))
    if tag and tag != "auto":
        tagged = [p for p in candidates if p.stem.endswith(f"_{tag}")]
        if tagged:
            candidates = tagged
    if kind == "he":
        pref = [p for p in candidates if "_HE" in p.name]
    else:
        pref = [p for p in candidates if f"_{marker}" in p.name or marker in p.name]
    if not pref:
        pref = candidates
    if not pref:
        return None
    return pref[0]


# ---------------------------------------------------------------------------
# 单 patch 处理
# ---------------------------------------------------------------------------
def process_pair(he_path: pathlib.Path, ihc_path: pathlib.Path,
                 args, out_dir: pathlib.Path) -> dict[str, Any]:
    t0 = time.time()
    # 以文件名里的实际 tag 为准。即使用户写了 --tag rigid，
    # 目录里实际是 _norigid，也不能把输出名写成 _norigid_rigid。
    tag = tag_of(he_path.stem, None)
    base_stem, prefix, marker = standard_stem(
        he_path, tag, getattr(args, "prefix", "") or "",
        getattr(args, "marker", None) or args.stain,
    )
    if getattr(args, "marker", None):
        marker = args.marker

    layout = getattr(args, "layout", "image_all")
    if layout == "image_all":
        he_out_dir = out_dir / "he_all"
        he_geo_out_dir = out_dir / "he_geo_all"
        ihc_out_dir = out_dir / "ihc_all"
        ihc_geo_out_dir = out_dir / "ihc_geo_all"
    else:
        he_out_dir = out_dir / "he"
        he_geo_out_dir = out_dir / "he_geo"
        ihc_out_dir = out_dir / "ihc"
        ihc_geo_out_dir = out_dir / "ihc_geo"
    qc_out_dir = out_dir / "qc"
    matches_out_dir = out_dir / "matches"
    if getattr(args, "out_geo_dir", None):
        ihc_geo_out_dir = pathlib.Path(args.out_geo_dir)

    he_img = imread_rgb(he_path)
    ihc_img = imread_rgb(ihc_path)
    if he_img.shape[:2] != ihc_img.shape[:2]:
        ihc_img = cv2.resize(ihc_img, (he_img.shape[1], he_img.shape[0]),
                             interpolation=cv2.INTER_AREA)

    # 工作分辨率
    he_work_color = resize_to(he_img, args.work_scale, cv2.INTER_AREA)
    ihc_work_color = resize_to(ihc_img, args.work_scale, cv2.INTER_AREA)

    # SIFT 和 ECC 用不同的预处理：
    # - SIFT 需要局部对比度，默认 CLAHE
    # - ECC 对细胞纹理不敏感，用灰度 + 强低通，只看组织级结构
    he_sift = prepare(he_work_color, "he", args.prep, args.blur_sigma * args.work_scale)
    ihc_sift = prepare(ihc_work_color, "ihc", args.prep, args.blur_sigma * args.work_scale)
    he_gray = gray(he_work_color)
    ihc_gray = gray(ihc_work_color)
    he_eval = prepare(he_work_color, "he", "blur",
                      args.ecc_blur_sigma * args.work_scale)
    ihc_eval = prepare(ihc_work_color, "ihc", "blur",
                       args.ecc_blur_sigma * args.work_scale)

    he_mask = tissue_mask(he_work_color) if args.use_tissue_mask else None
    ihc_mask = tissue_mask(ihc_work_color) if args.use_tissue_mask else None

    sift_res = None
    ecc_res = None
    chosen = MatchResult()
    method_used = "identity"

    if args.method in ("sift", "auto"):
        sift_res = sift_match(he_sift, ihc_sift, he_mask, ihc_mask, args)
        if sift_res.M is not None:
            ok, why = transform_ok(
                sift_res.M, args.max_shift, args.max_rot,
                args.min_scale, args.max_scale
            )
            if sift_res.n_inliers >= args.min_inliers and ok:
                chosen = sift_res
                method_used = "sift"
            else:
                sift_res.reason = (
                    f"SIFT 未接受: inliers={sift_res.n_inliers}<{args.min_inliers}"
                    if sift_res.n_inliers < args.min_inliers else f"SIFT 先验不通过: {why}"
                )

    if args.method in ("ecc", "auto") and method_used == "identity":
        ecc_res = ecc_match(he_gray, ihc_gray, he_mask, ihc_mask, args)
        if ecc_res.M is not None:
            ok, why = transform_ok(
                ecc_res.M, args.max_shift, args.max_rot,
                args.min_scale, args.max_scale
            )
            if ecc_res.ecc_cc >= args.min_ecc_cc and ok:
                chosen = ecc_res
                method_used = "ecc"
            else:
                ecc_res.reason = (
                    f"ECC 未接受: cc={ecc_res.ecc_cc:.3f}<{args.min_ecc_cc}"
                    if ecc_res.ecc_cc < args.min_ecc_cc else f"ECC 先验不通过: {why}"
                )

    if chosen.M is None:
        chosen.M = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
        method_used = "identity"
        reason = (ecc_res.reason if ecc_res is not None and ecc_res.reason
                  else (sift_res.reason if sift_res is not None else "未运行匹配"))
        if reason:
            chosen.reason = reason

    # 评估
    ev = evaluate_transform(
        he_eval, ihc_eval, chosen.M, args.work_scale, he_mask, ihc_mask
    )
    shift = affine_shift(chosen.M)
    scale, rot = affine_scale_rot(chosen.M)

    status = "accepted"
    reasons = []
    if method_used == "identity":
        status = "rejected"
        reasons.append(chosen.reason or "无可用变换")
    else:
        if not np.isfinite(ev["ncc_gain"]) or ev["ncc_gain"] < args.min_ncc_gain:
            status = "rejected"
            reasons.append(
                f"NCC 未提升 ({ev['ncc_before']:.3f}->{ev['ncc_after']:.3f})"
            )
        if args.require_better and ev["ncc_after"] + 1e-9 < ev["ncc_before"]:
            status = "rejected"
            reasons.append("NCC after < before")

    # 全分辨率 warp（全局 ECC / SIFT 的仿射）
    M = chosen.M
    ihc_warped = cv2.warpAffine(
        ihc_img, M.astype(np.float32), (he_img.shape[1], he_img.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255),
    )

    # 可选的局部非刚性细化：在全局 warp 后估平滑位移场
    local = None
    local_used = False
    local_reason = ""
    field_for_geojson = None
    if getattr(args, "ecc_local", False) and status == "accepted":
        local = local_ecc_refine(he_img, ihc_warped, args, he_mask, ihc_mask)
        if local.get("ok"):
            # 用与全局 ev 完全相同的 HE 低通图、mask 和额外模糊来评估，
            # 避免“局部自己的 NCC”和“全局 NCC”口径不一致。
            local_lp = _lowpass_work(local["ihc_warped"], "ihc", args)
            local_blur = cv2.GaussianBlur(
                local_lp, (0, 0), max(1.0, 3.0 * args.work_scale)
            )
            local_after = ncc(ev["he_eval"], local_blur, ev["eval_mask"])
            local_gain = local_after - ev["ncc_after"]
            local["ncc_before"] = ev["ncc_after"]
            local["ncc_after"] = local_after
            local["gain"] = local_gain
            if local_gain >= args.local_min_gain:
                ihc_warped = local["ihc_warped"]
                method_used = f"{method_used}+local"
                local_used = True
                field_for_geojson = (local["dx"], local["dy"], local["work_scale"])
            else:
                local_reason = (
                    f"局部 NCC 提升不足 ({local_gain:.4f} "
                    f"< {args.local_min_gain})"
                )
        else:
            local_reason = local.get("reason", "局部 ECC 失败")

    ncc_after = local["ncc_after"] if local_used else ev["ncc_after"]
    info = {
        "he_file": str(he_path.resolve()),
        "ihc_file": str(ihc_path.resolve()),
        "base_stem": base_stem,
        "prefix": prefix,
        "marker": marker,
        "tag": tag or "",
        "method": method_used,
        "status": status,
        "n_kp_he": sift_res.n_kp_he if sift_res else 0,
        "n_kp_ihc": sift_res.n_kp_ihc if sift_res else 0,
        "n_good": sift_res.n_good if sift_res else 0,
        "n_inliers": sift_res.n_inliers if sift_res else 0,
        "inlier_ratio": sift_res.inlier_ratio if sift_res else 0.0,
        "median_residual": sift_res.median_residual if sift_res else float("nan"),
        "ecc_cc": ecc_res.ecc_cc if ecc_res else float("nan"),
        "shift_px": shift,
        "rotation_deg": rot,
        "scale": scale,
        "ncc_before": ev["ncc_before"],
        "ncc_after": ncc_after,
        "ncc_gain": ncc_after - ev["ncc_before"],
        "M00": M[0, 0], "M01": M[0, 1], "M02": M[0, 2],
        "M10": M[1, 0], "M11": M[1, 1], "M12": M[1, 2],
        "local_used": local_used,
        "local_reason": local_reason,
        "local_blocks": local.get("n_blocks", 0) if local else 0,
        "local_cc_med": local.get("cc_med", float("nan")) if local else float("nan"),
        "local_cc_min": local.get("cc_min", float("nan")) if local else float("nan"),
        "local_max_shift": local.get("max_shift", float("nan")) if local else float("nan"),
        "local_ncc_before": local.get("ncc_before", float("nan")) if local else float("nan"),
        "local_ncc_after": local.get("ncc_after", float("nan")) if local else float("nan"),
        "local_ncc_gain": local.get("gain", float("nan")) if local else float("nan"),
        "field_file": "",
        "reason": "; ".join(reasons),
        "elapsed_s": round(time.time() - t0, 3),
    }

    if local_used and getattr(args, "save_field", False):
        p = out_dir / "field" / f"{base_stem}_local_field.npz"
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p, dx=local["dx"], dy=local["dy"],
            work_scale=local["work_scale"],
        )
        info["field_file"] = str(p.resolve())

    stem = base_stem
    if args.save_matches and sift_res is not None and sift_res.matches_img is not None:
        p = matches_out_dir / f"{stem}_sift_matches.png"
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), cv2.cvtColor(sift_res.matches_img, cv2.COLOR_RGB2BGR))

    # ---- HE 输出：图像 / GeoJSON，统一成 image_all 的命名 ----
    he_out_path = ""
    if layout == "image_all" or getattr(args, "copy_he", False):
        p = he_out_dir / f"{stem}.tif"
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(he_path, p)
        he_out_path = str(p.resolve())

    he_geo_in = find_geo_file(
        _candidate_geo_dirs(getattr(args, "he_geo_dir", None),
                            pathlib.Path(args.he_dir), "he"),
        base_stem, "he", tag, marker,
    )
    he_geo_out_path = ""
    if he_geo_in is not None:
        p = he_geo_out_dir / f"{stem}_HE.geojson"
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(he_geo_in, p)
        he_geo_out_path = str(p.resolve())

    # ---- QC ----
    qc_path = qc_out_dir / f"{stem}_qc.png"
    make_qc_image(he_img, ihc_img, ihc_warped, info, str(qc_path))

    # ---- IHC 输出：图像 / GeoJSON ----
    ihc_out_path = ""
    if args.save_warped or layout == "image_all":
        p = ihc_out_dir / f"{stem}_IHC_tile_{marker}.tif"
        imwrite_rgb(p, ihc_warped)
        ihc_out_path = str(p.resolve())

    ihc_geo_in = find_geo_file(
        _candidate_geo_dirs(getattr(args, "ihc_geo_dir", None),
                            pathlib.Path(args.ihc_dir), "ihc"),
        base_stem, "ihc", tag, marker,
    )
    ihc_geo_out_path = ""
    if ihc_geo_in is not None and (
            layout == "image_all" or getattr(args, "out_geo_dir", None)):
        p = ihc_geo_out_dir / f"{stem}_IHC_{marker}.geojson"
        if status == "accepted":
            n = warp_geojson(ihc_geo_in, p, M, field=field_for_geojson)
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ihc_geo_in, p)
            try:
                with open(ihc_geo_in, encoding="utf-8") as f:
                    n = len(json.load(f).get("features", []))
            except Exception:
                n = 0
        ihc_geo_out_path = str(p.resolve())
        info["geojson_in"] = str(ihc_geo_in.resolve())
        info["geojson_out"] = ihc_geo_out_path
        info["geojson_features"] = n

    info["he_out"] = he_out_path
    info["he_geo_out"] = he_geo_out_path
    info["ihc_out"] = ihc_out_path
    info["ihc_geo_out"] = ihc_geo_out_path
    return info


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main() -> int:
    p = argparse.ArgumentParser(
        description="HE/IHC patch 级配准细化（SIFT / ECC / auto）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--he-dir", default=None, help="HE patch 目录")
    p.add_argument("--ihc-dir", default=None, help="IHC patch 目录")
    p.add_argument("--out-dir", required=True, help="输出目录")
    p.add_argument("--manifest", default=None,
                   help="可选 csv（两列 he,ihc），指定配对")
    p.add_argument("--he-glob", default="*.tif", help="HE 文件 glob，默认 *.tif")
    p.add_argument("--tag", default="auto",
                   help="文件名后缀标记，如 rigid/norigid；默认 auto 自动识别")
    p.add_argument("--stain", default="KI67", help="IHC 染色名，默认 KI67")
    p.add_argument("--prefix", default="",
                   help="HE 文件名不含切片前缀时，手工指定，如 2615446-1")
    p.add_argument("--marker", default=None,
                   help="强制 IHC 后缀，如 HER2/ER/KI67/PR；默认按前缀 -1~-4 推断")
    p.add_argument("--layout", choices=["image_all", "flat"], default="image_all",
                   help="输出目录结构；image_all=he_all/he_geo_all/ihc_all/ihc_geo_all")
    p.add_argument("--method", choices=["sift", "ecc", "auto"], default="auto")
    p.add_argument("--prep", choices=["gray", "clahe", "hema", "od", "tissue", "blur"],
                   default="clahe")
    p.add_argument("--work-scale", type=float, default=0.5,
                   help="匹配时的工作分辨率比例，默认 0.5")
    p.add_argument("--blur-sigma", type=float, default=0.0,
                   help="预处理高斯模糊 sigma（原图尺度），默认 0")
    p.add_argument("--use-tissue-mask", action="store_true", default=True)
    p.add_argument("--no-tissue-mask", dest="use_tissue_mask",
                   action="store_false")

    # SIFT
    p.add_argument("--sift-contrast", type=float, default=0.01)
    p.add_argument("--sift-edge", type=float, default=10)
    p.add_argument("--ratio", type=float, default=0.75,
                   help="Lowe ratio，默认 0.75")
    p.add_argument("--match-scale-min", type=float, default=0.8)
    p.add_argument("--match-scale-max", type=float, default=1.25)
    p.add_argument("--match-angle-tol", type=float, default=20.0)
    p.add_argument("--ransac-thresh", type=float, default=3.0,
                   help="RANSAC 重投影阈值（工作分辨率像素），默认 3")

    # ECC
    p.add_argument("--ecc-motion", choices=["translation", "euclidean", "affine"],
                   default="translation",
                   help="默认 translation；要估旋转用 euclidean，但要更严格 QC")
    p.add_argument("--ecc-iters", type=int, default=500)
    p.add_argument("--ecc-eps", type=float, default=1e-6)
    p.add_argument("--ecc-gauss", type=int, default=5)
    p.add_argument("--ecc-blur-sigma", type=float, default=10.0,
                   help="ECC 前额外低通 sigma（原图尺度），默认 10")
    p.add_argument("--ecc-use-mask", action="store_true", default=False,
                   help="ECC 是否使用组织 mask；默认不用（mask 容易把 ECC 拉偏）")
    p.add_argument("--min-ecc-cc", type=float, default=0.20)

    # 局部非刚性（grid ECC + 平滑位移场）
    p.add_argument("--ecc-local", action="store_true", default=True,
                   help="全局 ECC 后做局部非刚性细化（默认开启）")
    p.add_argument("--no-ecc-local", dest="ecc_local", action="store_false",
                   help="关闭局部非刚性细化")
    p.add_argument("--local-block", type=int, default=192,
                   help="局部块大小（原图像素），默认 192（更准，但比 384 慢）")
    p.add_argument("--local-step", type=int, default=96,
                   help="局部块步长（原图像素），默认 96")
    p.add_argument("--local-sigma", type=float, default=None,
                   help="位移场平滑 sigma（原图像素）；默认 block/6")
    p.add_argument("--local-max-shift", type=float, default=40.0,
                   help="局部残差最大平移（原图像素），默认 40")
    p.add_argument("--local-min-cc", type=float, default=0.25,
                   help="局部块 ECC 最低 cc，默认 0.25")
    p.add_argument("--local-min-gain", type=float, default=0.005,
                   help="局部 NCC 至少提升多少才接受，默认 0.005")
    p.add_argument("--local-iters", type=int, default=200,
                   help="每个局部块的 ECC 迭代次数，默认 200")

    # 先验 / QC
    p.add_argument("--max-shift", type=float, default=120.0,
                   help="允许的最大残差平移（原图像素）")
    p.add_argument("--max-rot", type=float, default=10.0,
                   help="允许的最大旋转（度）")
    p.add_argument("--min-scale", type=float, default=0.9)
    p.add_argument("--max-scale", type=float, default=1.1)
    p.add_argument("--min-inliers", type=int, default=15)
    p.add_argument("--max-residual", type=float, default=3.0)
    p.add_argument("--min-ncc-gain", type=float, default=0.0,
                   help="NCC 至少提升多少才接受，默认 0（允许持平）")
    p.add_argument("--require-better", action="store_true", default=True,
                   help="要求 NCC after >= before")
    p.add_argument("--allow-worse", dest="require_better", action="store_false")

    # 输出
    p.add_argument("--save-warped", action="store_true", help="保存 warp 后的 IHC tif")
    p.add_argument("--save-matches", action="store_true", help="保存 SIFT 匹配图")
    p.add_argument("--save-field", action="store_true",
                   help="保存局部非刚性位移场 npz")
    p.add_argument("--copy-he", action="store_true", default=False,
                   help="flat 模式下也复制 HE 图像到输出目录")
    p.add_argument("--he-geo-dir", default=None, help="HE GeoJSON 目录")
    p.add_argument("--ihc-geo-dir", default=None, help="IHC GeoJSON 目录")
    p.add_argument("--out-geo-dir", default=None,
                   help="IHC GeoJSON 输出目录；默认 <out>/ihc_geo_all")
    p.add_argument("--dry-run", action="store_true", help="只打印配对，不处理")
    args = p.parse_args()

    if not args.he_dir or not args.ihc_dir:
        if not args.manifest:
            p.error("需要 --he-dir/--ihc-dir 或 --manifest")
    if args.work_scale <= 0 or args.work_scale > 1:
        p.error("--work-scale 必须在 (0,1]")
    if not (0 <= args.ratio <= 1):
        p.error("--ratio 必须在 [0,1]")
    if args.min_scale > args.max_scale:
        p.error("--min-scale 不能大于 --max-scale")

    pairs = resolve_pairs(args)
    if not pairs:
        print("[ERROR] 没有找到任何 HE/IHC 配对", file=sys.stderr)
        return 2

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"共 {len(pairs)} 对 patch")
    print(f"方法={args.method}  prep={args.prep}  work_scale={args.work_scale}  "
          f"layout={args.layout}  ecc_local={args.ecc_local}")
    print(f"输出={out_dir}")
    if args.dry_run:
        for he, ihc in pairs:
            tag = tag_of(he.stem, None)
            base, prefix, marker = standard_stem(
                he, tag, args.prefix or "", args.marker or args.stain)
            print(f"  {he.name}\n    -> {ihc.name}")
            print(f"    输出 IHC: {base}_IHC_tile_{marker}.tif")
            print(f"    输出 geo: {base}_IHC_{marker}.geojson")
        return 0

    rows = []
    n_ok = 0
    n_rej = 0
    for i, (he_path, ihc_path) in enumerate(pairs, 1):
        print(f"\n[{i}/{len(pairs)}] {he_path.name}")
        print(f"         IHC: {ihc_path.name}")
        try:
            info = process_pair(he_path, ihc_path, args, out_dir)
        except Exception as ex:
            import traceback
            traceback.print_exc()
            info = {
                "he_file": str(he_path.resolve()),
                "ihc_file": str(ihc_path.resolve()),
                "method": "error", "status": "error",
                "reason": str(ex)[:500],
            }
        rows.append(info)
        if info.get("status") == "accepted":
            n_ok += 1
            print(f"  accepted: {info.get('method')}  "
                  f"shift={info.get('shift_px', 0):.1f}px  "
                  f"rot={info.get('rotation_deg', 0):.2f}deg  "
                  f"NCC {info.get('ncc_before', 0):.3f}->{info.get('ncc_after', 0):.3f}  "
                  f"({info.get('elapsed_s', 0):.1f}s)")
        else:
            n_rej += 1
            print(f"  {info.get('status')}: {info.get('reason', '')}")

    fields = [
        "he_file", "ihc_file", "base_stem", "prefix", "marker", "tag",
        "method", "status",
        "n_kp_he", "n_kp_ihc", "n_good", "n_inliers", "inlier_ratio",
        "median_residual", "ecc_cc", "shift_px", "rotation_deg", "scale",
        "ncc_before", "ncc_after", "ncc_gain",
        "local_used", "local_reason", "local_blocks", "local_cc_med",
        "local_cc_min", "local_max_shift", "local_ncc_before",
        "local_ncc_after", "local_ncc_gain", "field_file",
        "M00", "M01", "M02", "M10", "M11", "M12",
        "reason", "elapsed_s",
        "he_out", "he_geo_out", "ihc_out", "ihc_geo_out",
        "geojson_in", "geojson_out", "geojson_features",
    ]
    csv_path = out_dir / "transforms.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    report = {
        "n_pairs": len(pairs),
        "accepted": n_ok,
        "rejected": n_rej,
        "method": args.method,
        "prep": args.prep,
        "work_scale": args.work_scale,
        "transforms_csv": str(csv_path.resolve()),
        "rows": rows,
    }
    with open(out_dir / "report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"\n完成：accepted={n_ok} rejected={n_rej}")
    print(f"CSV: {csv_path}")
    print(f"report: {out_dir / 'report.json'}")
    print(f"QC: {out_dir / 'qc'}")
    return 0 if n_ok else 1


if __name__ == "__main__":
    sys.exit(main())
