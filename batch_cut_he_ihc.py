#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""批量切割 HE/IHC tile，并生成 QuPath 手动配准所需的 GeoJSON。

数据目录默认：
  /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test

每张 HE 图对应一张 IHC 配准图，命名规则：
  2615446-1       -> 2615446-C
  2616167-16-1    -> 2616167-16C
  2616225-3-1     -> 2616225-3C
即 HE 末尾的 -1/-2/-3/-4 分别对应 IHC 的 C/E/K/P。

坐标表里的 (x, y) 单位是微米（QuPath 勾选 calibrated location 时显示的坐标）。
脚本会按 HE SVS 的 mpp 换算成 level-0 像素，再复用
qupath_manual_register.py 的裁图 / GeoJSON / 预览逻辑。

与逐条调用 qupath_manual_register.py 相比，本脚本对同一张切片
只加载一次 HE dat 和 IHC dat，然后连续切 15 个 tile，避免反复
加载几百 MB 的 dat。

常用命令：
  # 1) 只检查文件、配对和坐标是否合法
  .venv/bin/python batch_cut_he_ihc.py --check

  # 2) 打印将要执行的任务，不真正裁图
  .venv/bin/python batch_cut_he_ihc.py --dry-run

  # 3) 先跑一张图验证
  .venv/bin/python batch_cut_he_ihc.py --only 2616225-3-1 --tile 1,2

  # 4) 全量跑（默认参数与给定命令一致）
  .venv/bin/python batch_cut_he_ihc.py

  # 5) 用 CSV 配置：只改路径 / patch 数 / 坐标，不改代码（推荐）
  .venv/bin/python batch_cut_he_ihc.py --config out/patch_config.csv

  # 断点续跑：已经成功的 tile 会自动跳过；要强制重跑加 --force
  .venv/bin/python batch_cut_he_ihc.py

切 tile 时会一并裁出对应的肿瘤 mask：
  mask 源默认 <data-root>/mask/<HE stem>.tif（与 HE level-0 对齐的 uint8
  类别图：0 背景 / 1 肿瘤 / 2 间质 / 3 小叶 / 4 坏死），只保留 class 1，
  输出二值 0/255 的 PNG：<stem>_mask.png。
  也可以在 CSV 配置里用 mask_wsi 列指定其它 mask 路径。
  找不到 mask 时只警告并跳过，不影响 HE/IHC tile；加 --no-mask-tile 可显式关闭。

输出：
  <out-root>/<HE stem>/<HE stem>_he_tile_...[_IHC_tile_<marker>].{tif,...}
  <out-root>/<HE stem>/<HE stem>_he_tile_..._mask.png    肿瘤二值 mask
  <out-root>/.batch_state/...   每个 tile 的完成标记和日志
  <out-root>/tile_index.csv     全部坐标、输出文件和状态
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
import traceback

import cv2
import numpy as np
import openslide
import tifffile
import zarr

import qupath_manual_register as qmr

DEFAULT_DATA_ROOT = pathlib.Path(
    "/media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test"
)
DEFAULT_QPATH_BIN = qmr.QPATH_BIN
PAIR_LETTER = {"1": "C", "2": "E", "3": "K", "4": "P"}
# HE 末尾编号 -> IHC 染色后缀
# -1=ER, -2=PR, -3=HER2, -4=KI67
STAIN_SUFFIX = {"1": "_ER", "2": "_PR", "3": "_HER2", "4": "_KI67"}
# 输出布局：flat=全部放输出根目录；image=分到 he/ihc/he_geo/ihc_geo/mask 子目录
LAYOUT_SUBDIRS = {"he": "he", "ihc": "ihc",
                  "he_geo": "he_geo", "ihc_geo": "ihc_geo",
                  "mask": "mask"}
# 处理逻辑变化时递增，旧的 .batch_state 标记会自动失效并重跑。
# 4 = 增加肿瘤 mask tile；旧 tile 会重新生成以补齐 mask。
STATE_VERSION = 4

# HE 切片末尾编号 -> IHC 染色字母
# 每张 HE 的 15 个 tile 中心，单位微米，键是原坐标表里的序号。
COORDS_UM = {
    "2615446-1": {
        1: (13000, 5000),
        2: (13500, 8000),
        3: (19000, 8000),
        4: (15000, 10000),
        5: (13500, 12700),
        6: (27600, 8000),
        7: (23600, 2600),
        8: (12000, 17000),
        9: (14700, 17800),
        10: (16000, 16500),
        11: (21600, 5500),
        12: (17600, 5500),
        13: (13400, 14200),
        14: (11700, 17400),
        15: (12900, 17400),
    },
    "2615446-2": {
        1: (2500, 4000),
        2: (3700, 15000),
        3: (3900, 14000),
        4: (4500, 14000),
        5: (5700, 12700),
        6: (7000, 10000),
        7: (8000, 9400),
        8: (7500, 5600),
        9: (19000, 7900),
        10: (18500, 13200),
        11: (19600, 13900),
        12: (20000, 14600),
        13: (2700, 17400),
        14: (5800, 17300),
        15: (6500, 16100),
    },
    "2615446-3": {
        1: (21900, 7200),
        2: (23000, 8000),
        3: (26000, 15100),
        4: (15100, 17500),
        5: (13500, 12700),
        6: (23700, 12800),
        7: (32100, 10200),
        8: (33300, 10000),
        9: (33200, 12000),
        10: (33200, 13400),
        11: (31800, 15600),
        12: (32700, 16500),
        13: (20800, 17500),
        14: (21900, 17400),
        15: (23000, 13700),
    },
    "2615446-4": {
        1: (6280, 3560),
        2: (6730, 7500),
        3: (6730, 8500),
        4: (6280, 10000),
        5: (9300, 12700),
        6: (8500, 8000),
        7: (4760, 17300),
        8: (4700, 17000),
        9: (11500, 10200),
        10: (11500, 8000),
        11: (11500, 5000),
        12: (13500, 6800),
        13: (20800, 8100),
        14: (20900, 8300),
        15: (7600, 17500),
    },
    "2616167-16-1": {
        1: (3900, 4000),
        2: (4900, 4000),
        3: (5900, 4000),
        4: (6900, 4000),
        5: (11800, 4400),
        6: (11500, 13100),
        7: (12500, 14200),
        8: (5900, 12500),
        9: (6900, 12500),
        10: (7900, 12500),
        11: (5900, 11000),
        12: (18100, 15100),
        13: (12500, 8100),
        14: (13300, 8300),
        15: (7600, 15200),
    },
    "2616167-16-2": {
        1: (9000, 7500),
        2: (10500, 7500),
        3: (9000, 8500),
        4: (10000, 10000),
        5: (9300, 12700),
        6: (10200, 10900),
        7: (14000, 11000),
        8: (12000, 17000),
        9: (14700, 17800),
        10: (16000, 16500),
        11: (21600, 13700),
        12: (20000, 13000),
        13: (13400, 14200),
        14: (11700, 15400),
        15: (12900, 15400),
    },
    "2616167-16-3": {
        1: (13000, 5000),
        2: (13500, 8000),
        3: (19000, 8000),
        4: (15000, 10000),
        5: (13500, 12700),
        6: (10000, 8000),
        7: (9500, 5600),
        8: (7600, 16200),
        9: (7700, 15200),
        10: (6500, 16500),
        11: (9600, 8500),
        12: (7800, 7800),
        13: (17500, 14200),
        14: (17700, 15400),
        15: (12900, 14700),
    },
    "2616167-16-4": {
        1: (12100, 4500),
        2: (13500, 8000),
        3: (19000, 8000),
        4: (15000, 10000),
        5: (13500, 12700),
        6: (20600, 11100),
        7: (23600, 14700),
        8: (12000, 17000),
        9: (14700, 17800),
        10: (16000, 16500),
        11: (21600, 4440),
        12: (17600, 5500),
        13: (13400, 14200),
        14: (11700, 17400),
        15: (12900, 17400),
    },
    "2616225-3-1": {
        1: (13000, 4700),
        2: (10100, 6900),
        3: (9400, 5100),
        4: (19500, 7800),
        5: (19500, 8800),
        6: (20000, 8800),
        7: (20600, 8800),
        8: (12000, 17000),
        9: (20300, 11800),
        # 原表写的是 237000,11300；237000 um 远超切片范围，
        # 按 23700,11300 处理（23700 在切片范围内）。
        10: (23700, 11300),
        11: (21600, 12100),
        12: (12600, 15500),
        13: (13700, 14400),
        14: (11400, 14500),
        15: (8100, 12800),
    },
    "2616225-3-3": {
        1: (13000, 5000),
        2: (14800, 8000),
        3: (19400, 9400),
        4: (19400, 10000),
        5: (20000, 10600),
        6: (15000, 15300),
        7: (14100, 15000),
        8: (9900, 14700),
        9: (11600, 16000),
        10: (10300, 17500),
        11: (20300, 12800),
        12: (12600, 15500),
        13: (14100, 15100),
        14: (11400, 15500),
        15: (8100, 11100),
    },
    "2616225-3-4": {
        1: (13000, 5000),
        2: (15000, 7400),
        3: (19000, 8000),
        4: (19000, 9000),
        5: (19000, 10700),
        6: (19600, 8400),
        7: (19600, 9000),
        8: (20000, 9700),
        9: (14700, 17800),
        10: (16000, 15200),
        11: (23000, 11400),
        12: (17600, 10500),
        13: (17600, 11000),
        14: (17500, 12500),
        15: (15600, 14900),
    },
}


# ---------------------------------------------------------------------------
# 日志 / 参数 / 文件配对
# ---------------------------------------------------------------------------
class Logger:
    def __init__(self, path):
        self.path = pathlib.Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(self.path, "a", encoding="utf-8")

    def __call__(self, msg=""):
        line = str(msg)
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()

    def close(self):
        try:
            self.f.close()
        except Exception:
            pass


def _fmt_secs(sec):
    if sec < 60:
        return f"{sec:.1f}s"
    return f"{sec / 60:.1f}min"


def find_ihc_stem(he_stem, ihc_dir):
    """2615446-1 -> 2615446-C；2616167-16-1 -> 2616167-16C。"""
    m = re.search(r"-(\d)$", he_stem)
    if not m:
        return None
    letter = PAIR_LETTER.get(m.group(1))
    if not letter:
        return None
    prefix = he_stem[:m.start()]
    for cand in (prefix + letter, prefix + "-" + letter):
        if (pathlib.Path(ihc_dir) / f"{cand}_warped.tiff").is_file():
            return cand
    return None


def stain_suffix(he_stem):
    """2615446-1 -> _ER；2615446-3 -> _HER2；..."""
    m = re.search(r"-(\d)$", he_stem)
    if not m:
        return ""
    return STAIN_SUFFIX.get(m.group(1), "")


def he_mpp(slide):
    for k in ("openslide.mpp-x", "openslide.mpp-y"):
        try:
            mpp = float(slide.properties.get(k))
            if mpp > 0:
                return mpp
        except Exception:
            pass
    return 0.26264


def _resolve_path(value, data_root, default_dir, default_name):
    """配置里的路径：空 -> 默认目录；相对路径 -> 相对 data_root。"""
    value = ("" if value is None else str(value)).strip()
    if not value:
        return pathlib.Path(data_root) / default_dir / default_name
    p = pathlib.Path(value).expanduser()
    if not p.is_absolute():
        p = pathlib.Path(data_root) / p
    return p


def resolve_slide(he_stem, data_root, overrides=None):
    data_root = pathlib.Path(data_root)
    ov = (overrides or {}).get(he_stem, {})
    ihc_stem = ov.get("ihc_stem") or ""
    ihc_wsi_override = ov.get("ihc_wsi") or ""
    if not ihc_stem and not ihc_wsi_override:
        ihc_stem = find_ihc_stem(he_stem, data_root / "ihc")
    if ihc_wsi_override and not ihc_stem:
        base = pathlib.Path(ihc_wsi_override).name
        if base.endswith("_warped.tiff"):
            ihc_stem = base[:-len("_warped.tiff")]
        else:
            ihc_stem = pathlib.Path(base).stem
    if not ihc_stem and not ihc_wsi_override:
        raise FileNotFoundError(f"找不到 {he_stem} 对应的 IHC 配准图")
    return {
        "he_stem": he_stem,
        "ihc_stem": ihc_stem,
        "he_wsi": _resolve_path(ov.get("he_wsi"), data_root, "he",
                                f"{he_stem}.svs"),
        "he_dat": _resolve_path(ov.get("he_dat"), data_root, "he_dat",
                                f"{he_stem}.dat"),
        "ihc_wsi": _resolve_path(
            ihc_wsi_override, data_root, "ihc",
            f"{ihc_stem}_warped.tiff" if ihc_stem else ""
        ),
        "ihc_dat": _resolve_path(ov.get("ihc_dat"), data_root, "ihc_dat",
                                 f"{ihc_stem}_warped.dat"),
        "mask_wsi": _resolve_path(ov.get("mask_wsi"), data_root, "mask",
                                  f"{he_stem}.tif"),
    }


def slide_out_dir(he_stem, out_root, overrides=None):
    ov = (overrides or {}).get(he_stem, {})
    val = ("" if ov.get("out_dir") is None else str(ov["out_dir"])).strip()
    if not val:
        return pathlib.Path(out_root) / he_stem
    p = pathlib.Path(val).expanduser()
    return p if p.is_absolute() else pathlib.Path(out_root) / p


def _norm_key(s):
    return (s or "").strip().lower()


def load_patch_config(path, data_root):
    """读取 CSV 配置。

    列名（大小写不敏感）：
      slide,index,x_um,y_um[,he_wsi,he_dat,ihc_wsi,ihc_dat,ihc_stem,
      mask_wsi,out_dir]

    - 一行一个 patch；每张切片的行数就是 patch 数。
    - index 可省略，省略时按该切片出现顺序编号 1..N。
    - 路径可写绝对路径，或相对 --data-root 的路径。
    - 空路径 = 按默认目录和 HE/IHC 命名规则自动查找。
    """
    p = pathlib.Path(path)
    if not p.is_file():
        raise SystemExit(f"配置文件不存在：{p}")
    records = []
    explicit = {}
    with open(p, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise SystemExit(f"配置文件没有表头：{p}")
        reader.fieldnames = [_norm_key(x) for x in reader.fieldnames]
        for lineno, raw in enumerate(reader, 2):
            row = {_norm_key(k): (v.strip() if isinstance(v, str) else v)
                   for k, v in raw.items() if k is not None}
            slide = row.get("slide") or row.get("he_stem") or row.get("name")
            if not slide:
                continue
            x = row.get("x_um") or row.get("x")
            y = row.get("y_um") or row.get("y")
            if x in (None, "") or y in (None, ""):
                raise SystemExit(f"{p}:{lineno} 缺少 x_um/y_um")
            idx_raw = row.get("index") or row.get("patch") or row.get("id")
            idx = None
            if idx_raw not in (None, ""):
                try:
                    idx = int(float(idx_raw))
                except ValueError:
                    raise SystemExit(f"{p}:{lineno} index 不是整数：{idx_raw}")
                used = explicit.setdefault(slide, set())
                if idx in used:
                    raise SystemExit(
                        f"{p}:{lineno} {slide} 的 index {idx} 重复"
                    )
                used.add(idx)
            ov = {}
            for key in ("he_wsi", "he_dat", "ihc_wsi", "ihc_dat",
                        "ihc_stem", "mask_wsi", "out_dir"):
                val = row.get(key)
                if val not in (None, ""):
                    ov[key] = val
            records.append({
                "lineno": lineno, "slide": slide, "x": float(x),
                "y": float(y), "idx": idx, "ov": ov,
            })

    # index 省略时，从该切片已有最大 index 往后编号，避免和显式 index 冲突。
    next_idx = {s: (max(v) + 1 if v else 1) for s, v in explicit.items()}
    for rec in records:
        if rec["idx"] is None:
            slide = rec["slide"]
            used = explicit.setdefault(slide, set())
            n = next_idx.get(slide, 1)
            while n in used:
                n += 1
            rec["idx"] = n
            used.add(n)
            next_idx[slide] = n + 1

    coords, overrides = {}, {}
    for rec in records:
        slide = rec["slide"]
        slot = coords.setdefault(slide, {})
        if rec["idx"] in slot:
            raise SystemExit(
                f"{p}:{rec['lineno']} {slide} 的 index {rec['idx']} 重复"
            )
        slot[rec["idx"]] = (rec["x"], rec["y"])
        ov = overrides.setdefault(slide, {})
        for key, val in rec["ov"].items():
            if key in ov and ov[key] != val:
                raise SystemExit(
                    f"{p}:{rec['lineno']} {slide} 的 {key} 与前面行不一致"
                )
            ov[key] = val
    if not coords:
        raise SystemExit(f"配置文件没有有效数据：{p}")
    return coords, overrides


def tile_geometry(cx_um, cy_um, slide_mpp, tile_size, margin, out_mpp):
    """与 qupath_manual_register.py 完全一致的像素/缩放换算。"""
    cx = int(round(float(cx_um) / slide_mpp))
    cy = int(round(float(cy_um) / slide_mpp))
    out_scale = float(slide_mpp) / float(out_mpp)
    out_w = int(tile_size) + 2 * int(margin)
    out_h = out_w
    base_w = max(1, int(round(out_w / out_scale)))
    base_h = max(1, int(round(out_h / out_scale)))
    x0 = int(round(cx - base_w / 2.0))
    y0 = int(round(cy - base_h / 2.0))
    return {
        "cx": cx,
        "cy": cy,
        "out_scale": out_scale,
        "out_w": out_w,
        "out_h": out_h,
        "base_w": base_w,
        "base_h": base_h,
        "x0": x0,
        "y0": y0,
    }


def tile_stem(g, tile_size, margin, out_mpp, slide_mpp, he_stem):
    """输出文件名公共前缀，例如：
    2615446-1_he_tile_cx49497_cy19037_1000_m50_mpp0.5
    """
    stem = (f"{he_stem}_he_tile_cx{g['cx']}_cy{g['cy']}_"
            f"{int(tile_size)}_m{int(margin)}")
    if abs(float(out_mpp) - float(slide_mpp)) > 1e-9:
        stem += f"_mpp{float(out_mpp):g}"
    return stem


# ---------------------------------------------------------------------------
# 打开图像：同一张切片只开一次
# ---------------------------------------------------------------------------
class HeReader:
    def __init__(self, path):
        self.path = str(path)
        self.slide = openslide.OpenSlide(self.path)
        self.w, self.h = self.slide.dimensions
        self.mpp = he_mpp(self.slide)

    def read(self, x0, y0, w, h):
        canvas = np.full((h, w, 3), 255, dtype=np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(self.w, x0 + w), min(self.h, y0 + h)
        if sx1 > sx0 and sy1 > sy0:
            region = self.slide.read_region(
                (sx0, sy0), 0, (sx1 - sx0, sy1 - sy0)
            ).convert("RGB")
            canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = np.asarray(region)
        return canvas

    def close(self):
        try:
            self.slide.close()
        except Exception:
            pass


class IhcReader:
    """读取 IHC warped TIFF，并映射到 HE 的像素网格。"""

    def __init__(self, path, he_base_w, he_base_h):
        self.path = str(path)
        self.tf = tifffile.TiffFile(self.path)
        z = zarr.open(self.tf.aszarr(), mode="r")
        if not hasattr(z, "shape") and hasattr(z, "keys"):
            keys = list(z.keys())
            z = z["0"] if "0" in keys else z[keys[0]]
        self.z = z
        self.h, self.w = int(z.shape[0]), int(z.shape[1])
        self.rx = self.w / float(he_base_w)
        self.ry = self.h / float(he_base_h)

    def read(self, he_x0, he_y0, he_w, he_h):
        ix0 = int(round(he_x0 * self.rx))
        iy0 = int(round(he_y0 * self.ry))
        iw_req = max(1, int(round(he_w * self.rx)))
        ih_req = max(1, int(round(he_h * self.ry)))
        tmp = np.full((ih_req, iw_req, 3), 255, dtype=np.uint8)
        sx0, sy0 = max(0, ix0), max(0, iy0)
        sx1, sy1 = min(self.w, ix0 + iw_req), min(self.h, iy0 + ih_req)
        if sx1 > sx0 and sy1 > sy0:
            arr = np.asarray(self.z[sy0:sy1, sx0:sx1])
            if arr.ndim == 2:
                arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
            elif arr.shape[-1] == 1:
                arr = np.repeat(arr, 3, axis=2)
            elif arr.shape[-1] == 4:
                arr = arr[..., :3]
            tmp[sy0 - iy0:sy1 - iy0, sx0 - ix0:sx1 - ix0] = arr
        if (ih_req, iw_req) != (he_h, he_w):
            tmp = cv2.resize(tmp, (he_w, he_h), interpolation=cv2.INTER_AREA)
        return tmp

    def close(self):
        try:
            self.tf.close()
        except Exception:
            pass


class MaskReader:
    """读取与 HE level-0 对齐的组织类别图，只保留肿瘤 class 1。

    默认 mask（<data-root>/mask/<HE stem>.tif）是 uint8 的 5 级金字塔，
    level-0 尺寸与 HE SVS 完全一致，所以直接复用 HE tile 的像素几何裁切，
    不需要额外配准。输出是 0/255 的二图，背景全黑，NaN/越界补 0。
    """

    def __init__(self, path, he_base_w, he_base_h):
        self.path = str(path)
        ext = pathlib.Path(self.path).suffix.lower()
        self.tf = None
        if ext in (".tif", ".tiff"):
            self.tf = tifffile.TiffFile(self.path)
            z = zarr.open(self.tf.aszarr(), mode="r")
            if not hasattr(z, "shape") and hasattr(z, "keys"):
                keys = list(z.keys())
                z = z["0"] if "0" in keys else z[keys[0]]
            self.z = z
            self.h, self.w = int(z.shape[0]), int(z.shape[1])
        else:
            arr = cv2.imread(self.path, cv2.IMREAD_UNCHANGED)
            if arr is None:
                raise ValueError(f"无法读取 mask：{self.path}")
            if arr.ndim == 3:
                arr = arr[..., 0]
            self.z = arr
            self.h, self.w = int(arr.shape[0]), int(arr.shape[1])
        self.rx = self.w / float(he_base_w)
        self.ry = self.h / float(he_base_h)

    def read(self, he_x0, he_y0, he_w, he_h):
        ix0 = int(round(he_x0 * self.rx))
        iy0 = int(round(he_y0 * self.ry))
        iw_req = max(1, int(round(he_w * self.rx)))
        ih_req = max(1, int(round(he_h * self.ry)))
        canvas = np.zeros((ih_req, iw_req), dtype=np.uint8)
        sx0, sy0 = max(0, ix0), max(0, iy0)
        sx1, sy1 = min(self.w, ix0 + iw_req), min(self.h, iy0 + ih_req)
        if sx1 > sx0 and sy1 > sy0:
            arr = np.asarray(self.z[sy0:sy1, sx0:sx1])
            if arr.ndim == 3:
                arr = arr[..., 0]
            canvas[sy0 - iy0:sy1 - iy0, sx0 - ix0:sx1 - ix0] = arr
        if (ih_req, iw_req) != (he_h, he_w):
            # 类别图缩放必须用最近邻，否则会把背景/肿瘤插值出中间值。
            canvas = cv2.resize(canvas, (he_w, he_h),
                                interpolation=cv2.INTER_NEAREST)
        return (canvas == 1).astype(np.uint8) * 255

    def close(self):
        if self.tf is not None:
            try:
                self.tf.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# QuPath 校验：一次进程校验一批 GeoJSON
# ---------------------------------------------------------------------------
_QP_VALIDATE_MANY = r"""
import qupath.lib.io.GsonTools
import com.google.gson.JsonParser
def inputs = new File(args[0]).readLines().findAll { it.trim().length() > 0 }
int totalBad = 0
for (input in inputs) {
  input = input.trim()
  def json = new JsonParser().parse(new FileReader(new File(input))).getAsJsonObject()
  def arr = json.getAsJsonArray("features")
  def gson = GsonTools.getInstance(true)
  int ok = 0
  int bad = 0
  for (el in arr) {
    try {
      def obj = gson.fromJson(el, qupath.lib.objects.PathObject.class)
      if (obj != null && obj.getROI() != null) ok++
      else bad++
    } catch (e) { bad++ }
  }
  println "QP_VALIDATE ${input} total=${arr.size()} ok=${ok} bad=${bad}"
  totalBad += bad
}
if (totalBad > 0) System.exit(2)
"""


class QpValidator:
    def __init__(self, qupath_bin, log):
        self.bin = str(qupath_bin)
        self.log = log
        self.tmp = None
        self.list_tmp = None
        self.available = os.path.isfile(self.bin)
        if not self.available:
            log(f"[WARN] 找不到 QuPath：{self.bin}，跳过校验")
            return
        fd = tempfile.NamedTemporaryFile(
            "w", suffix=".groovy", delete=False, encoding="utf-8"
        )
        fd.write(_QP_VALIDATE_MANY)
        fd.close()
        self.tmp = fd.name
        fd = tempfile.NamedTemporaryFile(
            "w", suffix=".txt", delete=False, encoding="utf-8"
        )
        fd.close()
        self.list_tmp = fd.name

    def validate(self, paths):
        if not self.available:
            return
        # QuPath 的 --args 只接受一个字符串，因此把待校验文件列表写进
        # 一个临时文本文件，再让 Groovy 逐行读取。
        with open(self.list_tmp, "w", encoding="utf-8") as f:
            for p in paths:
                f.write(str(p) + "\n")
        r = subprocess.run(
            [self.bin, "script", self.tmp, "--args", self.list_tmp],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, timeout=1800,
        )
        seen = 0
        for line in r.stdout.splitlines():
            if "QP_VALIDATE" in line:
                seen += 1
                self.log("      " + line)
        if r.returncode != 0 or seen != len(paths):
            detail = self._failure_detail(r)
            if r.returncode != 0:
                raise RuntimeError(f"QuPath 校验失败：\n{detail}")
            raise RuntimeError(
                f"QuPath 校验未返回全部结果（{seen}/{len(paths)}）：\n{detail}"
            )

    @staticmethod
    def _failure_detail(r):
        """把退出码和（可能为空的）输出都写进报错，方便区分启动崩溃和校验不通过。"""
        lines = r.stdout.splitlines()
        detail = [f"退出码={r.returncode}"]
        if r.returncode < 0:
            # Unix 下子进程被信号杀死时 returncode 为负，例如 -11 = SIGSEGV（段错误）
            sig = "未知信号"
            try:
                import signal
                sig = signal.Signals(-r.returncode).name
            except (ValueError, AttributeError):
                pass
            detail.append(
                f"进程被信号终止（{sig}）：通常是 QuPath 启动阶段就崩溃，"
                "尚未执行到 GeoJSON 校验"
            )
        if not r.stdout.strip():
            detail.append("stdout 为空（无任何输出，符合启动即崩溃的特征）")
        else:
            detail.append(f"stdout 共 {len(lines)} 行，末尾 {min(20, len(lines))} 行：")
            detail.append("\n".join(lines[-20:]))
        return "\n".join(detail)

    def close(self):
        for p in (self.tmp, self.list_tmp):
            if p:
                try:
                    os.remove(p)
                except OSError:
                    pass


# ---------------------------------------------------------------------------
# 单个 tile：复用 qupath_manual_register.py 的 GeoJSON / TIFF / 预览逻辑
# ---------------------------------------------------------------------------
def process_tile(he, ihc, mask, he_info, ihc_info, g, args, paths, out_dir,
                 tile_index, center_um, validator, log):
    t0 = time.time()
    cx_um, cy_um = center_um
    tile_size = int(args.tile_size)
    margin = int(args.margin)
    out_mpp = float(args.out_mpp)
    out_w, out_h = g["out_w"], g["out_h"]

    layout = getattr(args, "layout", "flat")
    dirs = layout_dirs(out_dir, layout)
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    image_layout = layout == "image"

    if args.no_ihc_tile:
        ihc_tile = None
    else:
        ihc_tile = ihc.read(g["x0"], g["y0"], g["base_w"], g["base_h"])

    tile = he.read(g["x0"], g["y0"], g["base_w"], g["base_h"])
    log(f"    HE SVS {he.w}x{he.h}, base mpp={he.mpp}, "
        f"base canvas=({g['x0']},{g['y0']}) {g['base_w']}x{g['base_h']}")
    if ihc_tile is not None:
        log(f"    IHC base {ihc.w}x{ihc.h}, "
            f"scale to HE ({ihc.rx:.6f},{ihc.ry:.6f})")

    # 肿瘤 mask：与 HE 共用同一套 level-0 像素几何，类别图缩放用最近邻。
    mask_tile = None
    if mask is not None and not getattr(args, "no_mask_tile", False):
        mask_tile = mask.read(g["x0"], g["y0"], g["base_w"], g["base_h"])

    if (out_w, out_h) != (g["base_w"], g["base_h"]):
        interp = cv2.INTER_AREA if out_w < g["base_w"] else cv2.INTER_LINEAR
        tile = cv2.resize(tile, (out_w, out_h), interpolation=interp)
        if ihc_tile is not None:
            ihc_tile = cv2.resize(ihc_tile, (out_w, out_h),
                                  interpolation=interp)
        if mask_tile is not None:
            mask_tile = cv2.resize(mask_tile, (out_w, out_h),
                                   interpolation=cv2.INTER_NEAREST)
    log(f"    output mpp={out_mpp:g}, scale={g['out_scale']:.6f}, "
        f"canvas={out_w}x{out_h}")

    he_sx0, he_sy0 = qmr._scale_to_he(he_info, he.w, he.h)
    ihc_sx0, ihc_sy0 = qmr._scale_to_he(ihc_info, he.w, he.h)
    he_sx, he_sy = he_sx0 * g["out_scale"], he_sy0 * g["out_scale"]
    ihc_sx, ihc_sy = ihc_sx0 * g["out_scale"], ihc_sy0 * g["out_scale"]
    x0_out = g["x0"] * g["out_scale"]
    y0_out = g["y0"] * g["out_scale"]
    slide_mpp = he.mpp

    log(f"    proc->base HE {he_sx0:.6f},{he_sy0:.6f}  "
        f"IHC {ihc_sx0:.6f},{ihc_sy0:.6f}")
    he_feats = qmr._make_features(
        he_info, he_sx, he_sy, x0_out, y0_out, out_w, out_h,
        float(args.simplify) * g["out_scale"], "HE", (255, 0, 0),
        point_mode=False, clip_pad=float(args.overflow) * g["out_scale"],
    )
    ihc_feats = qmr._make_features(
        ihc_info, ihc_sx, ihc_sy, x0_out, y0_out, out_w, out_h,
        float(args.simplify) * g["out_scale"], "IHC", (0, 255, 0),
        point_mode=bool(args.ihc_points),
        clip_pad=float(args.overflow) * g["out_scale"],
    )
    log(f"    HE features={len(he_feats)}  "
        f"IHC features={len(ihc_feats)}")

    stain = stain_suffix(paths["he_stem"])
    stem = tile_stem(g, tile_size, margin, out_mpp, slide_mpp,
                     paths["he_stem"])
    he_gj = dirs["he_geo"] / f"{stem}_HE.geojson"
    ihc_gj = dirs["ihc_geo"] / f"{stem}_IHC{stain}.geojson"
    roi_gj = dirs["he_geo"] / f"{stem}_ROI.geojson"
    for p, feats in ((he_gj, he_feats), (ihc_gj, ihc_feats)):
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": feats}, f,
                      ensure_ascii=False, separators=(",", ":"))
        log(f"    {p.name}  ({p.stat().st_size / 1e6:.1f} MB)")

    m = margin
    core_out = tile_size
    ring = [[m, m], [m + core_out, m],
            [m + core_out, m + core_out], [m, m + core_out], [m, m]]
    roi = {"type": "FeatureCollection", "features": [{
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": {
            "objectType": "annotation",
            "classification": {"name": "ROI", "color": [255, 255, 0]},
            "name": f"core_{core_out}",
        },
    }]}
    if not image_layout:
        with open(roi_gj, "w", encoding="utf-8") as f:
            json.dump(roi, f, ensure_ascii=False, separators=(",", ":"))

    tif_path = dirs["he"] / f"{stem}.tif"
    ihc_tif_path = ((dirs["ihc"] / f"{stem}_IHC_tile{stain}.tif")
                    if ihc_tile is not None else None)
    mask_png = None
    if mask_tile is not None:
        mask_png = dirs["mask"] / f"{stem}_mask.png"
        if not cv2.imwrite(str(mask_png), mask_tile):
            raise RuntimeError(f"写入 mask 失败：{mask_png}")
        log(f"    {mask_png.name}  ({int((mask_tile > 0).sum())} 肿瘤像素)")
    meta = {
        "he_wsi": str(paths["he_wsi"].resolve()),
        "he_dat": str(paths["he_dat"].resolve()),
        "ihc_wsi": str(paths["ihc_wsi"].resolve()),
        "ihc_dat": str(paths["ihc_dat"].resolve()),
        "he_stem": paths["he_stem"],
        "ihc_stem": paths["ihc_stem"],
        "ihc_stain": stain.lstrip("_"),
        "stem": stem,
        "tile_index": int(tile_index),
        "center_x_um": float(cx_um),
        "center_y_um": float(cy_um),
        "he_base_w": he.w, "he_base_h": he.h, "he_mpp": slide_mpp,
        "center_x": g["cx"], "center_y": g["cy"],
        "center_unit_input": "um",
        "center_x_input": float(cx_um),
        "center_y_input": float(cy_um),
        "he_mpp_for_center": slide_mpp,
        "tile_size": tile_size, "margin": margin,
        "overflow": int(args.overflow),
        "canvas_x0": g["x0"], "canvas_y0": g["y0"],
        "base_canvas_w": g["base_w"], "base_canvas_h": g["base_h"],
        "canvas_w": out_w, "canvas_h": out_h,
        "out_mpp": out_mpp, "out_scale": g["out_scale"],
        "core_x0": g["x0"] + int(round(margin / g["out_scale"])),
        "core_y0": g["y0"] + int(round(margin / g["out_scale"])),
        "core_w": int(round(tile_size / g["out_scale"])),
        "core_h": int(round(tile_size / g["out_scale"])),
        "core_out_x0": m, "core_out_y0": m,
        "core_out_w": core_out, "core_out_h": core_out,
        "he_proc_to_base": [he_sx0, he_sy0],
        "ihc_proc_to_base": [ihc_sx0, ihc_sy0],
        "he_proc_to_tile": [he_sx, he_sy],
        "ihc_proc_to_tile": [ihc_sx, ihc_sy],
        "geojson_note": ("coordinates are output-tile pixels; "
                         "full = tile / out_scale + [canvas_x0, canvas_y0]"),
        "tile_file": str(tif_path.resolve()),
        "ihc_tile_file": str(ihc_tif_path.resolve()) if ihc_tif_path else None,
        "ihc_base_w": ihc.w, "ihc_base_h": ihc.h,
        "ihc_to_he_scale": [ihc.rx, ihc.ry],
        "mask_wsi": (str(paths["mask_wsi"].resolve())
                     if paths["mask_wsi"] and paths["mask_wsi"].is_file()
                     else None),
        "mask_tile_file": str(mask_png.resolve()) if mask_png else None,
        "mask_class": 1,
        "mask_encoding": "binary 0/255 PNG, tumor class=1",
    }
    nlev = qmr._write_pyramid(str(tif_path), tile, out_mpp, meta)
    meta["pyramid_levels"] = nlev
    log(f"    {tif_path.name}  levels={nlev}")
    if ihc_tif_path is not None:
        ihc_nlev = qmr._write_pyramid(str(ihc_tif_path), ihc_tile, out_mpp, meta)
        meta["ihc_pyramid_levels"] = ihc_nlev
        log(f"    {ihc_tif_path.name}  levels={ihc_nlev}")
    meta_path = out_dir / f"{stem}_meta.json"
    if not image_layout:
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    png = None
    if not args.no_preview and not image_layout:
        png = out_dir / f"{stem}_preview.png"
        qmr._render_preview(tile, he_feats, ihc_feats, str(png),
                            args.he_fill_alpha, args.ihc_fill_alpha)
        log(f"    {png.name}")
        if ihc_tile is not None:
            png_ihc = out_dir / f"{stem}_IHC_tile{stain}_preview.png"
            qmr._render_preview(ihc_tile, [], ihc_feats, str(png_ihc),
                                0.0, args.ihc_fill_alpha)
            log(f"    {png_ihc.name}")

    if not args.skip_validation:
        check_paths = [he_gj, ihc_gj]
        if not image_layout:
            check_paths.append(roi_gj)
        validator.validate(check_paths)

    expected = [he_gj, ihc_gj, tif_path]
    if not image_layout:
        expected.append(roi_gj)
        expected.append(meta_path)
    if ihc_tif_path is not None:
        expected.append(ihc_tif_path)
    if mask_png is not None:
        expected.append(mask_png)
    if png is not None:
        expected.append(png)
        if ihc_tile is not None:
            expected.append(out_dir / f"{stem}_IHC_tile{stain}_preview.png")
    for p in expected:
        if not p.is_file() or p.stat().st_size == 0:
            raise RuntimeError(f"输出文件缺失或为空：{p}")

    elapsed = time.time() - t0
    return {
        "stem": stem,
        "elapsed": elapsed,
        "outputs": [str(p) for p in expected],
    }


# ---------------------------------------------------------------------------
# 断点标记
# ---------------------------------------------------------------------------
def signature(args, paths, tile_index):
    def fsize(p):
        try:
            st = os.stat(p)
            return [st.st_size, int(st.st_mtime)]
        except OSError:
            return None

    return {
        "state_version": STATE_VERSION,
        "he_stem": paths["he_stem"],
        "stain": stain_suffix(paths["he_stem"]),
        "layout": getattr(args, "layout", "flat"),
        "center_um": list(args.center_um_map[paths["he_stem"]][tile_index]),
        "tile_size": int(args.tile_size),
        "margin": int(args.margin),
        "overflow": int(args.overflow),
        "out_mpp": float(args.out_mpp),
        "simplify": float(args.simplify),
        "ihc_points": bool(args.ihc_points),
        "no_ihc_tile": bool(args.no_ihc_tile),
        "no_mask_tile": bool(getattr(args, "no_mask_tile", False)),
        "no_preview": bool(args.no_preview),
        "validate": not bool(args.skip_validation),
        "files": {
            "he_wsi": fsize(paths["he_wsi"]),
            "he_dat": fsize(paths["he_dat"]),
            "ihc_wsi": fsize(paths["ihc_wsi"]),
            "ihc_dat": fsize(paths["ihc_dat"]),
            "mask_wsi": fsize(paths["mask_wsi"]),
        },
    }


def layout_dirs(out_dir, layout):
    """按输出布局返回各类文件所在目录。

    flat  : 全部放 out_dir
    image : out_dir/he、out_dir/ihc、out_dir/he_geo、out_dir/ihc_geo
    """
    out_dir = pathlib.Path(out_dir)
    if layout != "image":
        return {k: out_dir for k in LAYOUT_SUBDIRS}
    return {k: out_dir / v for k, v in LAYOUT_SUBDIRS.items()}


def state_dir(out_root):
    return pathlib.Path(out_root) / ".batch_state"


def read_state(out_root, he_stem, tile_index):
    p = state_dir(out_root) / he_stem / f"tile_{tile_index:02d}.json"
    if not p.is_file():
        return None, p
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f), p
    except Exception:
        return None, p


def write_state(out_root, he_stem, tile_index, data):
    _, p = read_state(out_root, he_stem, tile_index)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, p)


def done_matches(state, sig, out_dir):
    if not state or state.get("signature") != sig:
        return False
    for f in state.get("outputs", []):
        p = pathlib.Path(f)
        if not p.is_file() or p.stat().st_size == 0:
            return False
    return True


# ---------------------------------------------------------------------------
# 任务规划 / 检查
# ---------------------------------------------------------------------------
def selected_stems(args):
    stems = list(args.coords.keys())
    if args.only:
        tokens = [t.strip() for t in args.only.split(",") if t.strip()]
        stems = [s for s in stems if any(t in s for t in tokens)]
    if not stems:
        raise SystemExit("--only 没有匹配到任何切片")
    return stems


def selected_indices(args, he_stem):
    idxs = sorted(args.coords[he_stem].keys())
    if args.tile:
        want = []
        for tok in args.tile.split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                want.append(int(tok))
            except ValueError:
                raise SystemExit(f"--tile 里有非法序号：{tok}")
        missing = [i for i in want if i not in args.coords[he_stem]]
        if missing:
            raise SystemExit(f"{he_stem} 没有这些 tile 序号：{missing}")
        idxs = sorted(set(want))
    return idxs


def check_inputs(args):
    data_root = pathlib.Path(args.data_root)
    errors, warnings = [], []
    print(f"数据目录：{data_root}")
    print(f"输出目录：{pathlib.Path(args.out_root)}")
    n_tiles = 0
    for he_stem in selected_stems(args):
        print(f"\n== {he_stem}")
        try:
            paths = resolve_slide(he_stem, data_root, args.path_overrides)
        except Exception as ex:
            errors.append(str(ex))
            print(f"  [ERROR] {ex}")
            continue
        for key in ("he_wsi", "he_dat", "ihc_wsi", "ihc_dat"):
            p = paths[key]
            if not p.is_file():
                errors.append(f"缺少文件：{p}")
                print(f"  [ERROR] 缺少 {key}: {p}")
            else:
                print(f"  {key:8s}: {p.name}  ({p.stat().st_size / 1e6:.0f} MB)")
        mask_path = paths["mask_wsi"]
        mask_explicit = bool(
            (args.path_overrides or {}).get(he_stem, {}).get("mask_wsi")
        )
        if mask_path.is_file():
            print(f"  mask     : {mask_path.name}  "
                  f"({mask_path.stat().st_size / 1e6:.0f} MB)")
        elif mask_explicit:
            msg = f"缺少指定的 mask：{mask_path}"
            errors.append(msg)
            print(f"  [ERROR] {msg}")
        else:
            warnings.append(f"{he_stem}: 没找到 mask {mask_path}，该切片将跳过 mask tile")
            print(f"  [WARN] 没找到 mask：{mask_path}（将跳过 mask tile）")
        if not paths["he_wsi"].is_file():
            continue
        slide = openslide.OpenSlide(str(paths["he_wsi"]))
        sw, sh = slide.dimensions
        mpp = he_mpp(slide)
        slide.close()
        print(f"  HE size : {sw}x{sh} px, mpp={mpp:g}, "
              f"范围约 {sw * mpp:.0f}x{sh * mpp:.0f} um")
        if paths["ihc_wsi"].is_file():
            try:
                with tifffile.TiffFile(str(paths["ihc_wsi"])) as tf:
                    s = tf.series[0]
                    print(f"  IHC size: {s.shape[1]}x{s.shape[0]} px")
                    if int(s.shape[1]) != sw or int(s.shape[0]) != sh:
                        warnings.append(
                            f"{he_stem}: IHC {s.shape[1]}x{s.shape[0]} "
                            f"!= HE {sw}x{sh}，脚本会按比例缩放"
                        )
            except Exception as ex:
                errors.append(f"读 IHC 头失败：{paths['ihc_wsi']}: {ex}")
                print(f"  [ERROR] 读 IHC 头失败：{ex}")
        for idx in selected_indices(args, he_stem):
            n_tiles += 1
            x_um, y_um = args.coords[he_stem][idx]
            cx = x_um / mpp
            cy = y_um / mpp
            if not (0 <= cx <= sw and 0 <= cy <= sh):
                errors.append(
                    f"{he_stem} #{idx}: 中心 ({x_um},{y_um}) um 超出切片范围"
                )
                print(f"  [ERROR] #{idx:02d} ({x_um},{y_um}) um 越界")
                continue
            # 核心区域是否完整落在切片内（只警告，脚本会用白底补齐）
            core_w_um = args.tile_size * args.out_mpp
            left, right = x_um - core_w_um / 2, x_um + core_w_um / 2
            top, bottom = y_um - core_w_um / 2, y_um + core_w_um / 2
            if left < 0 or top < 0 or right > sw * mpp or bottom > sh * mpp:
                warnings.append(f"{he_stem} #{idx}: 核心区域部分越界，会白底补齐")
    print(f"\n共 {n_tiles} 个 tile")
    if warnings:
        print(f"\n[WARN] {len(warnings)} 条：")
        for w in warnings:
            print("  -", w)
    if errors:
        print(f"\n[ERROR] {len(errors)} 条：")
        for e in errors:
            print("  -", e)
        return False
    print("\n检查通过。")
    return True


def print_dry_run(args):
    data_root = pathlib.Path(args.data_root)
    out_root = pathlib.Path(args.out_root)
    print("\n计划任务：")
    n = 0
    for he_stem in selected_stems(args):
        paths = resolve_slide(he_stem, data_root, args.path_overrides)
        if not paths["he_wsi"].is_file():
            print(f"  [MISS] {paths['he_wsi']}")
            continue
        s = openslide.OpenSlide(str(paths["he_wsi"]))
        mpp = he_mpp(s)
        s.close()
        mask_note = ("mask=" + paths["mask_wsi"].name
                     if paths["mask_wsi"].is_file() else "mask=无")
        print(f"\n{he_stem}  ({paths['ihc_stem']}, {mask_note})")
        for idx in selected_indices(args, he_stem):
            x_um, y_um = args.coords[he_stem][idx]
            g = tile_geometry(x_um, y_um, mpp, args.tile_size,
                              args.margin, args.out_mpp)
            stem = tile_stem(g, args.tile_size, args.margin,
                             args.out_mpp, mpp, he_stem)
            n += 1
            print(f"  #{idx:02d} ({x_um:>6},{y_um:>6}) um -> "
                  f"({g['cx']:>6},{g['cy']:>6}) px  {stem}")
    print(f"\n共 {n} 个 tile，输出根目录：{out_root}")
    if getattr(args, "layout", "flat") == "image":
        print("输出布局：he/  ihc/  he_geo/  ihc_geo/  mask/")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def write_index_csv(out_root, rows, log):
    """合并写入 tile_index.csv。

    只跑 --only/--tile 时，不能把其它行覆盖掉；按 (slide, index)
    合并，index 为空时退回用 stem 作为键。
    """
    p = pathlib.Path(out_root) / "tile_index.csv"
    fields = ["slide", "ihc", "index", "center_x_um", "center_y_um",
              "center_x_px", "center_y_px", "out_dir", "stem", "status",
              "elapsed_s", "error"]

    def _key(r):
        # 优先用 stem 作为键：同一个 tile 的 index 可能因为配置重新编号，
        # 但 stem 不变；这样不会生成重复行。
        stem = str(r.get("stem", "") or "").strip()
        if stem:
            return (r.get("slide", ""), "stem:" + stem)
        idx = str(r.get("index", "") or "").strip()
        return (r.get("slide", ""), "index:" + idx)

    merged = {}
    if p.is_file():
        try:
            with open(p, encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f):
                    merged[_key(r)] = {k: r.get(k, "") for k in fields}
        except Exception:
            merged = {}
    for r in rows:
        merged[_key(r)] = {k: r.get(k, "") for k in fields}

    def _sort_key(r):
        idx = str(r.get("index", "") or "")
        try:
            return (r.get("slide", ""), 0, int(idx), r.get("stem", ""))
        except ValueError:
            return (r.get("slide", ""), 1, idx, r.get("stem", ""))

    ordered = sorted(merged.values(), key=_sort_key)
    tmp = p.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in ordered:
            w.writerow(r)
    os.replace(tmp, p)
    log(f"索引：{p}（{len(ordered)} 行）")


def run(args):
    data_root = pathlib.Path(args.data_root)
    out_root = pathlib.Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    # 注意：不要在这里创建 out_root/{he,ihc,he_geo,ihc_geo,mask}。
    # image 布局下真正的输出在 <out_root>/<切片名>/ 下，由 process_tile()
    # 调用 layout_dirs(out_dir, layout) 时按需创建；根目录这几个永远是空的。
    st = state_dir(out_root)
    st.mkdir(parents=True, exist_ok=True)
    log = Logger(st / "batch.log")
    log("=" * 78)
    log(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  开始批量裁图")
    log(f"data_root={data_root}")
    log(f"out_root={out_root}")
    log(f"tile_size={args.tile_size} margin={args.margin} "
        f"overflow={args.overflow} out_mpp={args.out_mpp} "
        f"simplify={args.simplify} validate={not args.skip_validation}")

    args.center_um_map = args.coords
    validator = QpValidator(args.qupath_bin, log) if not args.skip_validation else None
    rows = []
    counts = {"done": 0, "skipped": 0, "failed": 0}
    failed = []
    total_t0 = time.time()

    try:
        stems = selected_stems(args)
        for si, he_stem in enumerate(stems, 1):
            log("")
            log(f"=== 切片 {si}/{len(stems)}: {he_stem} ===")
            try:
                paths = resolve_slide(he_stem, data_root, args.path_overrides)
            except Exception as ex:
                log(f"[ERROR] {ex}")
                for idx in selected_indices(args, he_stem):
                    x_um, y_um = args.coords[he_stem][idx]
                    rows.append({
                        "slide": he_stem, "ihc": "", "index": idx,
                        "center_x_um": x_um, "center_y_um": y_um,
                        "center_x_px": "", "center_y_px": "",
                        "out_dir": "", "stem": "", "status": "failed",
                        "elapsed_s": "", "error": str(ex),
                    })
                    counts["failed"] += 1
                    failed.append(f"{he_stem} #{idx}: {ex}")
                continue
            # mask 是可选的（找不到就跳过），不能当作阻断条件。
            required = ("he_wsi", "he_dat", "ihc_wsi", "ihc_dat")
            missing = [paths[k] for k in required if not paths[k].is_file()]
            if missing:
                msg = "缺少文件：" + ", ".join(str(p) for p in missing)
                log(f"[ERROR] {msg}")
                for idx in selected_indices(args, he_stem):
                    x_um, y_um = args.coords[he_stem][idx]
                    rows.append({
                        "slide": he_stem, "ihc": paths["ihc_stem"],
                        "index": idx, "center_x_um": x_um,
                        "center_y_um": y_um, "center_x_px": "",
                        "center_y_px": "", "out_dir": "", "stem": "",
                        "status": "failed", "elapsed_s": "", "error": msg,
                    })
                    counts["failed"] += 1
                    failed.append(f"{he_stem} #{idx}: {msg}")
                continue

            out_dir = slide_out_dir(he_stem, out_root, args.path_overrides)
            out_dir.mkdir(parents=True, exist_ok=True)
            log(f"  HE  : {paths['he_wsi']}")
            log(f"  IHC : {paths['ihc_wsi']}")

            idx_list = selected_indices(args, he_stem)
            # 快速续跑：整张切片都已完成时不必加载几百 MB 的 dat。
            if not args.force:
                all_done = True
                probe = HeReader(paths["he_wsi"])
                probe_mpp = probe.mpp
                try:
                    for idx in idx_list:
                        x_um, y_um = args.coords[he_stem][idx]
                        g = tile_geometry(x_um, y_um, probe_mpp,
                                          args.tile_size, args.margin,
                                          args.out_mpp)
                        state, _ = read_state(out_root, he_stem, idx)
                        if not done_matches(state,
                                            signature(args, paths, idx),
                                            out_dir):
                            all_done = False
                            break
                finally:
                    probe.close()
                if all_done:
                    for idx in idx_list:
                        x_um, y_um = args.coords[he_stem][idx]
                        g = tile_geometry(x_um, y_um, probe_mpp,
                                          args.tile_size, args.margin,
                                          args.out_mpp)
                        stem = tile_stem(g, args.tile_size, args.margin,
                                         args.out_mpp, probe_mpp, he_stem)
                        state, _ = read_state(out_root, he_stem, idx)
                        counts["skipped"] += 1
                        rows.append({
                            "slide": he_stem, "ihc": paths["ihc_stem"],
                            "index": idx, "center_x_um": x_um,
                            "center_y_um": y_um, "center_x_px": g["cx"],
                            "center_y_px": g["cy"], "out_dir": str(out_dir),
                            "stem": stem, "status": "skipped",
                            "elapsed_s": (state or {}).get("elapsed", ""),
                            "error": "",
                        })
                    log(f"  全部 {len(idx_list)} 个 tile 已完成，"
                        f"跳过（不加载 dat）")
                    write_index_csv(out_root, rows, log)
                    continue

            he = None
            ihc = None
            mask = None
            he_info = ihc_info = None
            try:
                he = HeReader(paths["he_wsi"])
                log(f"  HE SVS {he.w}x{he.h}, mpp={he.mpp:g}")
                t = time.time()
                log(f"  加载 HE dat {paths['he_dat'].name} "
                    f"({paths['he_dat'].stat().st_size / 1e6:.0f} MB) ...")
                he_info, _ = qmr._load_nuclei(paths["he_dat"])
                log(f"  HE dat 完成，Nuclei={len(he_info['Nuclei'])}, "
                    f"{_fmt_secs(time.time() - t)}")

                t = time.time()
                log(f"  加载 IHC dat {paths['ihc_dat'].name} "
                    f"({paths['ihc_dat'].stat().st_size / 1e6:.0f} MB) ...")
                ihc_info, _ = qmr._load_nuclei(paths["ihc_dat"])
                log(f"  IHC dat 完成，Nuclei={len(ihc_info['Nuclei'])}, "
                    f"{_fmt_secs(time.time() - t)}")

                t = time.time()
                ihc = IhcReader(paths["ihc_wsi"], he.w, he.h)
                log(f"  IHC TIFF {ihc.w}x{ihc.h}, "
                    f"scale={ihc.rx:.6f},{ihc.ry:.6f}, "
                    f"打开 {_fmt_secs(time.time() - t)}")

                if (not getattr(args, "no_mask_tile", False)
                        and paths["mask_wsi"].is_file()):
                    t = time.time()
                    try:
                        mask = MaskReader(paths["mask_wsi"], he.w, he.h)
                    except Exception as ex:
                        log(f"[WARN] 加载 mask 失败，跳过 mask tile：{ex}")
                        mask = None
                    else:
                        log(f"  肿瘤 mask {mask.w}x{mask.h}, "
                            f"scale={mask.rx:.6f},{mask.ry:.6f}, "
                            f"打开 {_fmt_secs(time.time() - t)}")
            except Exception as ex:
                log(f"[ERROR] 打开/加载失败：{ex}")
                log(traceback.format_exc())
                for idx in selected_indices(args, he_stem):
                    x_um, y_um = args.coords[he_stem][idx]
                    rows.append({
                        "slide": he_stem, "ihc": paths["ihc_stem"],
                        "index": idx, "center_x_um": x_um,
                        "center_y_um": y_um, "center_x_px": "",
                        "center_y_px": "", "out_dir": str(out_dir),
                        "stem": "", "status": "failed", "elapsed_s": "",
                        "error": str(ex),
                    })
                    counts["failed"] += 1
                    failed.append(f"{he_stem} #{idx}: {ex}")
                for obj in (he, ihc, mask):
                    if obj is not None:
                        obj.close()
                continue

            try:
                for idx in selected_indices(args, he_stem):
                    x_um, y_um = args.coords[he_stem][idx]
                    g = tile_geometry(x_um, y_um, he.mpp, args.tile_size,
                                      args.margin, args.out_mpp)
                    stem = tile_stem(g, args.tile_size, args.margin,
                                     args.out_mpp, he.mpp, he_stem)
                    sig = signature(args, paths, idx)
                    state, _ = read_state(out_root, he_stem, idx)
                    if not args.force and done_matches(state, sig, out_dir):
                        log(f"\n  [#{idx:02d}] {stem}  已存在，跳过")
                        counts["skipped"] += 1
                        rows.append({
                            "slide": he_stem, "ihc": paths["ihc_stem"],
                            "index": idx, "center_x_um": x_um,
                            "center_y_um": y_um, "center_x_px": g["cx"],
                            "center_y_px": g["cy"], "out_dir": str(out_dir),
                            "stem": stem, "status": "skipped",
                            "elapsed_s": state.get("elapsed", ""),
                            "error": "",
                        })
                        continue

                    log(f"\n  [#{idx:02d}] center=({x_um},{y_um}) um -> "
                        f"({g['cx']},{g['cy']}) px")
                    log(f"        {stem}")
                    try:
                        result = process_tile(
                            he, ihc, mask, he_info, ihc_info, g, args,
                            paths, out_dir, idx, (x_um, y_um),
                            validator, log,
                        )
                        write_state(out_root, he_stem, idx, {
                            "he_stem": he_stem,
                            "ihc_stem": paths["ihc_stem"],
                            "tile_index": idx,
                            "done_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "signature": sig,
                            "elapsed": result["elapsed"],
                            "stem": result["stem"],
                            "outputs": result["outputs"],
                        })
                        counts["done"] += 1
                        rows.append({
                            "slide": he_stem, "ihc": paths["ihc_stem"],
                            "index": idx, "center_x_um": x_um,
                            "center_y_um": y_um, "center_x_px": g["cx"],
                            "center_y_px": g["cy"], "out_dir": str(out_dir),
                            "stem": stem, "status": "done",
                            "elapsed_s": f"{result['elapsed']:.1f}",
                            "error": "",
                        })
                        log(f"  完成，用时 {_fmt_secs(result['elapsed'])}")
                    except Exception as ex:
                        log(f"  [ERROR] tile #{idx} 失败：{ex}")
                        log(traceback.format_exc())
                        counts["failed"] += 1
                        failed.append(f"{he_stem} #{idx}: {ex}")
                        rows.append({
                            "slide": he_stem, "ihc": paths["ihc_stem"],
                            "index": idx, "center_x_um": x_um,
                            "center_y_um": y_um, "center_x_px": g["cx"],
                            "center_y_px": g["cy"], "out_dir": str(out_dir),
                            "stem": stem, "status": "failed",
                            "elapsed_s": "", "error": str(ex)[:500],
                        })
                        if args.stop_on_error:
                            raise
            except KeyboardInterrupt:
                raise
            except Exception:
                if args.stop_on_error:
                    raise
            finally:
                for obj in (he, ihc, mask):
                    try:
                        if obj is not None:
                            obj.close()
                    except Exception:
                        pass
                he = ihc = mask = None
                he_info = ihc_info = None
                gc.collect()
                try:
                    write_index_csv(out_root, rows, log)
                except Exception:
                    pass
    except KeyboardInterrupt:
        log("\n[中断] 收到 Ctrl+C，已完成的 tile 已记录，可直接重跑续传。")
    finally:
        if validator is not None:
            validator.close()
        try:
            write_index_csv(out_root, rows, log)
        except Exception:
            pass
        total = time.time() - total_t0
        log("")
        log("=" * 78)
        log(f"结束：完成 {counts['done']}，跳过 {counts['skipped']}，"
            f"失败 {counts['failed']}，总用时 {_fmt_secs(total)}")
        if failed:
            log("失败列表：")
            for f in failed:
                log("  - " + f)
        log(f"日志：{st / 'batch.log'}")
        log(f"索引：{out_root / 'tile_index.csv'}")
        log.close()

    return 0 if counts["failed"] == 0 else 1


def main():
    p = argparse.ArgumentParser(
        description="批量切 HE/IHC tile 并生成 QuPath 配准 GeoJSON"
    )
    p.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT),
                   help="数据根目录（含 he/he_dat/ihc/ihc_dat）")
    p.add_argument("--out-root", default=None,
                   help="输出根目录，默认 <data-root>/out")
    p.add_argument("--layout", choices=["flat", "image"], default="flat",
                   help="输出布局：flat=全放输出目录（默认）；"
                        "image=HE/IHC 图与 GeoJSON 分到 "
                        "he/ihc/he_geo/ihc_geo 四个子目录")
    p.add_argument("--config", default=None,
                   help="CSV 配置：slide,index,x_um,y_um[,he_wsi,he_dat,"
                        "ihc_wsi,ihc_dat,ihc_stem,mask_wsi,out_dir]；一行一个 patch")
    p.add_argument("--only", default=None,
                   help="只跑这些切片，逗号分隔，支持子串，如 2616225-3-1,2616167-16")
    p.add_argument("--tile", default=None,
                   help="只跑这些序号，逗号分隔，如 1,2,15")
    p.add_argument("--tile-size", type=int, default=1000,
                   help="核心 tile 边长（输出像素），默认 1000")
    p.add_argument("--margin", type=int, default=0,
                   help="四周冗余（输出像素），默认 0（patch 与标注同为 tile-size 大小）")
    p.add_argument("--overflow", type=int, default=0,
                   help="GeoJSON 额外保留到画布外的像素，默认 0")
    p.add_argument("--out-mpp", type=float, default=0.5,
                   help="输出 mpp，默认 0.5（20x）")
    p.add_argument("--simplify", type=float, default=0.5,
                   help="轮廓简化容差，默认 0.5")
    p.add_argument("--ihc-points", action="store_true",
                   help="IHC 导出点而不是多边形")
    p.add_argument("--he-fill-alpha", type=float, default=0.4,
                   help="预览 HE 填充 alpha，默认 0.4")
    p.add_argument("--ihc-fill-alpha", type=float, default=0.4,
                   help="预览 IHC 填充 alpha，默认 0.4")
    p.add_argument("--no-preview", action="store_true",
                   help="不生成预览 PNG")
    p.add_argument("--no-ihc-tile", action="store_true",
                   help="不输出 IHC tile")
    p.add_argument("--no-mask-tile", action="store_true",
                   help="不输出肿瘤 mask tile（默认切 <data-root>/mask/"
                        "<HE名>.tif 的 class 1）")
    p.add_argument("--skip-validation", action="store_true",
                   help="跳过 QuPath headless 校验（会快很多）")
    p.add_argument("--qupath-bin", default=DEFAULT_QPATH_BIN,
                   help="QuPath 可执行文件")
    p.add_argument("--force", action="store_true",
                   help="忽略完成标记，强制重跑")
    p.add_argument("--stop-on-error", action="store_true",
                   help="遇到第一个错误就停止")
    p.add_argument("--check", action="store_true",
                   help="只检查文件、配对、坐标范围，不裁图")
    p.add_argument("--dry-run", action="store_true",
                   help="只打印计划任务，不裁图")
    a = p.parse_args()

    if a.out_root is None:
        a.out_root = str(pathlib.Path(a.data_root) / "out")
    if a.config:
        a.coords, a.path_overrides = load_patch_config(a.config, a.data_root)
    else:
        a.coords, a.path_overrides = COORDS_UM, {}
    if a.tile_size <= 0 or a.margin < 0 or a.overflow < 0:
        p.error("--tile-size 必须 >0，--margin/--overflow 必须 >=0")
    if a.out_mpp <= 0:
        p.error("--out-mpp 必须 >0")
    for name in ("he_fill_alpha", "ihc_fill_alpha"):
        v = getattr(a, name)
        if not 0.0 <= v <= 1.0:
            p.error(f"--{name} 必须在 0-1 之间")

    if a.check:
        ok = check_inputs(a)
        if a.dry_run:
            print_dry_run(a)
        return 0 if ok else 1
    if a.dry_run:
        print_dry_run(a)
        return 0
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
