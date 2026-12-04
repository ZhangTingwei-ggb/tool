#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 hover_net WSI 推理输出的 json 批量转成 batch_cut_he_ihc.py 能读的 .dat

.dat 是 joblib 序列化的 dict，格式与 3.cellpose_he/*.dat 完全一致：
{
  "Nuclei": {
     <任意key>: {"box": [[y0,x0],[y1,x1]], "centroid": [x,y], "contour": [[x,y],...]},
     ...
  },
  "proc_resolution": {"resolution": <mpp>, "units": "mpp"},
  "base_resolution": {"resolution": [<mpp-x>, <mpp-y>], "units": "mpp"},
  "proc_dimensions": [H, W],   # level-0 尺寸，qmr 里 proc->base 缩放系数=1
  "base_dimensions": [H, W],
}
qmr._feature_from_entry 只读取 box / contour（centroid 可选），不会用到别的字段。

坐标说明：
  hover_net json 的 contour/centroid 是 [x, y]，在 --proc_mag 倍率下；
  本脚本按 objective_power / json["mag"] 把它们换算到 WSI level-0（base）像素坐标，
  这样 dat 里 proc_dimensions = base_dimensions，qmr 的缩放系数正好为 1。
  json 里的 bbox 不能直接用：infer/wsi.py 把 tile 左上角 (x_tile, y_tile) 加到了
  [[y,x],[y,x]] 格式的 bbox 上，导致它与 contour 错位（偏移随 tile 位置变化）。
  因此 dat 里的 box 一律由 contour 的最小值/最大值重新计算，保证自洽。

用法：
  # 先看会转哪些、是否有缺失
  /home/linjiatai/anaconda3/envs/linjiatai_4090/bin/python json_to_dat_hovernet.py --dry-run

  # 批量转换（默认只保留肿瘤细胞 type==1 / neopla）
  /home/linjiatai/anaconda3/envs/linjiatai_4090/bin/python json_to_dat_hovernet.py

  # 保留所有类型的核
  /home/linjiatai/anaconda3/envs/linjiatai_4090/bin/python json_to_dat_hovernet.py --all-types

然后让 batch_cut_he_ihc.py 读到这些 dat（二选一）：
  1) 拷到 data_root/he_dat/：<stem>.dat
  2) 在 patch_config.csv 里给每行写绝对 he_dat 路径
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import joblib
import numpy as np

DEFAULT_JSON_DIR = pathlib.Path(
    "/media/linjiatai/086399513677BED71/zhang/dataset/20260924_gd_he_ihc/5.he_tumur_seg/json"
)
DEFAULT_WSI_DIR = pathlib.Path(
    "/media/linjiatai/086399513677BED71/zhang/dataset/20260924_gd_he_ihc/1.he"
)
DEFAULT_OUT_DIR = pathlib.Path(
    "/media/linjiatai/086399513677BED71/zhang/dataset/20260924_gd_he_ihc/5.he_tumur_seg/dat"
)

EXTENSIONS = (".svs",)
#EXTENSIONS = (".svs", ".tif", ".tiff")


def find_wsi(wsi_dir: pathlib.Path, stem: str):
    for ext in EXTENSIONS:
        p = wsi_dir / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def read_slide_info(path: pathlib.Path):
    """返回 (H, W, mpp_x, mpp_y, objective_power)。"""
    import openslide

    slide = openslide.open_slide(str(path))
    try:
        w, h = slide.dimensions  # openslide: (width, height)
        props = slide.properties
        mpp_x = mpp_y = None
        for key in ("openslide.mpp-x", "openslide.mpp-y"):
            try:
                val = float(props[key])
                if key.endswith("x"):
                    mpp_x = val
                else:
                    mpp_y = val
            except Exception:
                pass
        if mpp_x is None and mpp_y is not None:
            mpp_x = mpp_y
        if mpp_y is None and mpp_x is not None:
            mpp_y = mpp_x
        op = None
        try:
            op = float(props[openslide.PROPERTY_NAME_OBJECTIVE_POWER])
        except Exception:
            pass
        return int(h), int(w), mpp_x, mpp_y, op
    finally:
        slide.close()


def convert_one(json_path, wsi_dir, out_dir, keep_types, all_types, overwrite, dry_run):
    stem = json_path.stem
    wsi = find_wsi(wsi_dir, stem)
    if wsi is None:
        return stem, "SKIP", "找不到对应 WSI（svs/tif/tiff）", 0, 0
    out_path = out_dir / f"{stem}.dat"
    if out_path.exists() and not overwrite:
        return stem, "SKIP", f"已存在 {out_path}（--overwrite 可覆盖）", 0, 0

    d = json.loads(json_path.read_text(encoding="utf-8"))
    nuc_in = d.get("nuc") or {}
    mag = float(d.get("mag") or 40)

    H, W, mpp_x, mpp_y, op = read_slide_info(wsi)
    if mpp_x is None:
        mpp_x = mpp_y = 0.25 / (mag / 40.0) if mag else 0.26264
    # hover_net 输出在 mag 倍率下，换算到 level-0：乘 objective_power/mag
    scale = (op / mag) if (op is not None and mag) else 1.0

    nuclei = {}
    n_kept = 0
    n_total = len(nuc_in)
    for key, e in nuc_in.items():
        if not all_types:
            if int(e.get("type", -1)) not in keep_types:
                continue
        contour = e.get("contour")
        if contour is None:
            continue
        cnt = np.asarray(contour, dtype=np.float64)
        if cnt.ndim != 2 or cnt.shape[0] < 3 or cnt.shape[1] != 2:
            continue
        # 不能用 hover_net json 的 bbox：infer/wsi.py 把 tile 左上角
        # (x_tile, y_tile) 加到了 [[y,x],[y,x]] 格式的 bbox 上，导致 bbox
        # 的 x/y 与 contour/centroid 不一致（偏移随 tile 位置变化）。
        # 下游 qmr._feature_from_entry 用 box 筛选、用 contour 画多边形，
        # 两者错位会让标注为空或跑到 patch 外。box 直接由 contour 算，保证自洽。
        ys, xs = cnt[:, 1], cnt[:, 0]
        box = np.array([[ys.min(), xs.min()], [ys.max(), xs.max()]],
                       dtype=np.float64)
        if scale != 1.0:
            box = box * scale
            cnt = cnt * scale
        entry = {
            "box": box.astype(np.float64),
            "contour": cnt.astype(np.float64),
        }
        if e.get("centroid") is not None:
            c = np.asarray(e["centroid"], dtype=np.float64)
            entry["centroid"] = (c * scale).astype(np.float64) if scale != 1.0 else c
        nuclei[str(key)] = entry
        n_kept += 1

    if not nuclei:
        return stem, "SKIP", "过滤后没有细胞核（检查 --type / json）", n_total, 0

    info = {
        "Nuclei": nuclei,
        "proc_resolution": {"resolution": float(mpp_x), "units": "mpp"},
        "base_resolution": {
            "resolution": np.array([float(mpp_x), float(mpp_y)], dtype=np.float64),
            "units": "mpp",
        },
        "proc_dimensions": np.array([H, W], dtype=np.int64),
        "base_dimensions": np.array([H, W], dtype=np.int64),
    }
    if dry_run:
        return stem, "DRY-RUN", f"{n_kept}/{n_total} nuclei, scale={scale:.4f}", n_total, n_kept
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(info, out_path, compress=3)
    return stem, "OK", f"{n_kept}/{n_total} nuclei, scale={scale:.4f}, {out_path.stat().st_size/1e6:.1f}MB", n_total, n_kept


def main():
    ap = argparse.ArgumentParser(description="hover_net json -> batch_cut_he_ihc.py 的 .dat")
    ap.add_argument("--json-dir", type=pathlib.Path, default=DEFAULT_JSON_DIR)
    ap.add_argument("--wsi-dir", type=pathlib.Path, default=DEFAULT_WSI_DIR)
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--type", type=int, action="append", default=None,
                    help="保留的 type 编号，可多次给；默认只保留 1（neopla 肿瘤细胞）")
    ap.add_argument("--all-types", action="store_true", help="保留所有类型的核")
    ap.add_argument("--overwrite", action="store_true", help="覆盖已存在的 dat")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不写文件")
    args = ap.parse_args()

    keep_types = set(args.type) if args.type else {1}
    json_dir = args.json_dir
    if not json_dir.is_dir():
        sys.exit(f"json 目录不存在：{json_dir}")

    files = sorted(json_dir.glob("*.json"))
    print(f"json: {len(files)} 个, 目录 {json_dir}")
    print(f"WSI : {args.wsi_dir}")
    print(f"输出: {args.out_dir}")
    print(f"保留类型: {'全部' if args.all_types else sorted(keep_types)}")
    if args.dry_run:
        print("=== DRY RUN ===（不写文件）")

    n_ok = n_skip = n_tot = 0
    for f in files:
        stem, status, msg, total, kept = convert_one(
            f, args.wsi_dir, args.out_dir, keep_types,
            args.all_types, args.overwrite, args.dry_run,
        )
        print(f"[{status:8s}] {stem:24s} {msg}")
        if status in ("OK", "DRY-RUN"):
            n_ok += 1
            n_tot += kept
        else:
            n_skip += 1
    print(f"\n完成：{n_ok} 张转换（共 {n_tot} 个核），{n_skip} 张跳过。")
    if not args.dry_run:
        print(f"dat 输出目录：{args.out_dir}")
        print("接入 batch_cut_he_ihc.py：把 dat 放到 <data_root>/he_dat/<stem>.dat，"
              "或在 patch_config.csv 里写 he_dat 绝对路径。")


if __name__ == "__main__":
    main()
