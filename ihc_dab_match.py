#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IHC DAB 阳性判定 + HE/IHC 细胞一对一匹配着色。

用途
----
输入：HE / IHC patch 原图（已配准） + 对应的 QuPath 细胞核分割 GeoJSON
（HE 标注分类为 HE / 亮黄 [255,234,0]，IHC 标注分类为 IHC / 绿色 [0,255,0]）。

步骤 1（IHC DAB 阳性判定）
    对 IHC 图做颜色反卷积（skimage.color.rgb2hed，即 H-DAB 反卷积），
    取 DAB 通道，计算每个 IHC 标注多边形内 DAB 光密度（OD）的平均值。
    平均 OD >= --dab-threshold（默认 0.02）判为阳性，GeoJSON 中该细胞的
    classification.color 改为红色 [239,68,68]（#ef4444），否则保持绿色 [0,255,0]。
    完全落在 patch 外、无法采样 DAB 的细胞保持原色不标记。

步骤 2（HE 侧匹配着色）
    根据第 1 步得到的 IHC 阳性细胞，与 HE 分割结果做一对一匹配
    （scipy.optimize.linear_sum_assignment / Hungarian 指派）：

      - 候选对：HE 与 IHC 阳性细胞质心距离 <= --max-dist（默认 20 像素）；
      - 重叠度：containment = 交集面积 / min(HE面积, IHC面积)，
        对大小偏差有的标注比较鲁棒（不像 IoU 那样强烈惩罚面积差异）；
      - 组合打分：score = w_dist * (1 - dist/max_dist) + w_overlap * containment
        （默认 w_dist = w_overlap = 0.5，可用 --w-dist/--w-overlap 调）；
      - Hungarian 一对一指派，保证一个 HE 细胞最多对应一个 IHC 阳性细胞；
      - 额外分数门槛 --min-score（默认 0.25）：score 不足的对宁可不匹配
        （未匹配的 HE 细胞保持亮黄 [255,234,0]），避免被迫的弱指派；哑列代价 0 参与竞争，
        只有 score > min_score 的候选对才可能被指派；
      - 未被指派 / 超距离上限 / 低于分数门槛的 HE 细胞改为亮黄 [255,234,0]（#ffea00）。
    匹配上的 HE 细胞 classification.color 改为红色 [239,68,68]（#ef4444）。

只改 classification.color，不修改标注的形状、数量、坐标及其他属性。

QuPath 按分类名着色（同名分类共享一种颜色），所以只改 color 的话
QuPath 里仍然全绿/全红。默认行为：阳性细胞的 classification.name
改为派生分类名（--ihc-pos-name / --he-pos-name，默认
"IHC: Positive" / "HE: Positive"）并置红，阴性/未匹配保持原名和原色；
这样 QuPath 里可以直接区分。若下游程序强依赖 "IHC"/"HE" 名字，
可用 --no-distinct-names 回退到“只改 color、name 不变”的旧行为。

目录约定（与 test2/image 一致，可用参数覆盖）
  he/        <stem>.tif
  ihc/       <stem>_IHC_tile_<STAIN>.tif
  he_geo/    <stem>_HE.geojson
  ihc_geo/   <stem>_IHC_<STAIN>.geojson

输出
  <output-dir>/ihc_geo/<原 IHC 文件名>.geojson  （颜色已按 DAB 结果修改）
  <output-dir>/he_geo/<原 HE 文件名>.geojson    （颜色已按匹配结果修改）
  默认 output-dir = <image根目录>/output_geojson，可用 --output-dir 指定。
  不生成报告文件；每个 patch 的统计只打印到 stdout。

常用命令
  # 先 dry-run 看会处理哪些 patch / 阳性概况
  /home/linjiatai/miniforge3/envs/core/bin/python ihc_dab_match.py \
      --root /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test2/image \
      --dry-run

  # 正式运行
/home/linjiatai/miniforge3/envs/core/bin/python ihc_dab_match.py \
    --root /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test2/image \
    --dab-threshold 0.015

    
  # 调整 DAB 阈值 / 距离上限
  /home/linjiatai/miniforge3/envs/core/bin/python ihc_dab_match.py \
      --root ... --dab-threshold 0.015 --max-dist 25
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import sys

import numpy as np
import cv2
import tifffile
from skimage.color import rgb2hed
from scipy.spatial import cKDTree
from scipy.optimize import linear_sum_assignment
from shapely.geometry import Polygon
import shapely

GREEN = [0, 255, 0]     # IHC 阴性（原色）
HE_YELLOW = [255, 234, 0]  # HE 未匹配（亮黄 #ffea00，与 image_view 显示一致）
RED = [239, 68, 68]        # 阳性 / 匹配上（#ef4444，与 image_view 强阳性同色）

BIG = 1e6             # Hungarian 中“不可匹配”的代价


# ---------------------------------------------------------------- 工具函数

def parse_args():
    p = argparse.ArgumentParser(description="IHC DAB 阳性判定 + HE 侧匹配着色")
    p.add_argument("--root", default="/media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test2/image",
                   help="image 根目录（默认 test2/image）")
    p.add_argument("--he-dir", default=None, help="覆盖 HE tif 目录（默认 <root>/he）")
    p.add_argument("--ihc-dir", default=None, help="覆盖 IHC tif 目录（默认 <root>/ihc）")
    p.add_argument("--he-geo-dir", default=None, help="覆盖 HE geojson 目录（默认 <root>/he_geo）")
    p.add_argument("--ihc-geo-dir", default=None, help="覆盖 IHC geojson 目录（默认 <root>/ihc_geo）")
    p.add_argument("--output-dir", default=None,
                   help="输出目录（默认 <root>/output_geojson），内部含 ihc_geo/ 和 he_geo/")
    p.add_argument("--dab-threshold", type=float, default=0.02,
                   help="细胞内 DAB 平均 OD 阈值，>= 该值判为阳性（默认 0.02）")
    p.add_argument("--max-dist", type=float, default=20.0,
                   help="HE 与 IHC 阳性细胞质心距离上限，单位像素（默认 20）")
    p.add_argument("--w-dist", type=float, default=0.5, help="距离项权重（默认 0.5）")
    p.add_argument("--w-overlap", type=float, default=0.5, help="重叠（containment）项权重（默认 0.5）")
    p.add_argument("--min-overlap", type=float, default=0.0,
                   help="额外门槛：匹配对的 containment 必须 >= 该值（默认 0.0，即不额外限制）")
    p.add_argument("--min-score", type=float, default=0.25,
                   help="组合打分门槛：score 低于该值不匹配（宁缺毋滥，默认 0.25）")
    p.add_argument("--no-distinct-names", dest="distinct_names", action="store_false",
                   help="不改 classification.name，只改 color（QuPath 里会和原来一样全绿/全红）")
    p.add_argument("--ihc-pos-name", default="IHC: Positive",
                   help="阳性 IHC 细胞的分类名（默认 'IHC: Positive'，QuPath 派生分类格式）")
    p.add_argument("--he-pos-name", default="HE: Positive",
                   help="匹配上的 HE 细胞的分类名（默认 'HE: Positive'）")
    p.add_argument("--dry-run", action="store_true", help="只打印会处理哪些 patch，不写文件")
    return p.parse_args()


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)


def set_classification(feature, name=None, rgb=None):
    """改 classification.name / .color；None 表示不改该项。"""
    props = feature.setdefault("properties", {})
    cls = props.setdefault("classification", {})
    if name is not None:
        cls["name"] = name
    if rgb is not None:
        cls["color"] = list(rgb)


def polygon_ring(feature):
    geom = feature.get("geometry") or {}
    coords = geom.get("coordinates") or []
    return coords[0] if coords else None


def cell_mean_dab(dab, ring):
    """计算多边形内 DAB 平均 OD；返回 (mean, n_pixels)。完全在图外返回 (None, 0)。"""
    H, W = dab.shape
    poly = np.asarray(ring, dtype=np.float64)
    if poly.shape[0] < 3:
        return None, 0
    x0 = max(int(np.floor(poly[:, 0].min())) - 1, 0)
    x1 = min(int(np.ceil(poly[:, 0].max())) + 2, W)
    y0 = max(int(np.floor(poly[:, 1].min())) - 1, 0)
    y1 = min(int(np.ceil(poly[:, 1].max())) + 2, H)
    if x1 <= x0 or y1 <= y0:
        return None, 0
    crop = dab[y0:y1, x0:x1]
    mask = np.zeros(crop.shape, dtype=np.uint8)
    pts = np.rint(poly - np.array([x0, y0])).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [pts], 1)
    n = int(mask.sum())
    if n == 0:
        return None, 0
    return float(crop[mask.astype(bool)].mean()), n


def make_shapely(ring):
    poly = Polygon(np.asarray(ring, dtype=np.float64))
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly


def match_one_to_one(he_polys, ihc_polys, max_dist, w_dist, w_overlap, min_overlap, min_score):
    """Hungarian 一对一匹配。返回 he_idx -> ihc_idx 的字典（只含成功匹配的）。"""
    n_he, n_ihc = len(he_polys), len(ihc_polys)
    if n_he == 0 or n_ihc == 0:
        return {}, []

    he_cent = np.array([p.centroid.coords[0] for p in he_polys])
    ihc_cent = np.array([p.centroid.coords[0] for p in ihc_polys])

    pairs = cKDTree(ihc_cent).query_ball_point(he_cent, r=max_dist)

    cand_i, cand_j = [], []
    for i, js in enumerate(pairs):
        for j in js:
            cand_i.append(i)
            cand_j.append(j)
    if not cand_i:
        return {}, []

    cand_i = np.array(cand_i, dtype=np.int64)
    cand_j = np.array(cand_j, dtype=np.int64)
    dists = np.linalg.norm(he_cent[cand_i] - ihc_cent[cand_j], axis=1)

    # 向量化求交集面积 -> containment（包含率）
    inter = shapely.area(shapely.intersection(
        np.array(he_polys, dtype=object)[cand_i],
        np.array(ihc_polys, dtype=object)[cand_j],
    ))
    he_areas = np.array([p.area for p in he_polys])
    ihc_areas = np.array([p.area for p in ihc_polys])
    containment = inter / np.maximum(np.minimum(he_areas[cand_i], ihc_areas[cand_j]), 1e-9)

    wd, wo = float(w_dist), float(w_overlap)
    s = wd + wo
    if s <= 0:
        wd, wo, s = 0.5, 0.5, 1.0
    wd, wo = wd / s, wo / s
    scores = wd * (1.0 - dists / max_dist) + wo * containment

    # Hungarian：真实列 = IHC 阳性，后面补 n_he 列哑列（代价 0 = “不匹配”）。
    # 真实代价 = min_score - score：只有 score > min_score 的候选对才有负代价、
    # 可能被指派；score 不足的对宁可让哑列赢，HE 保持原色。
    cost = np.full((n_he, n_ihc + n_he), BIG, dtype=np.float64)
    cost[cand_i, cand_j] = min_score - scores
    cost[:, n_ihc:] = 0.0

    row_ind, col_ind = linear_sum_assignment(cost)

    matched = {}
    match_info = []  # (he_idx, ihc_idx, dist, containment, score)
    pair_lookup = {(i, j): k for k, (i, j) in enumerate(zip(cand_i, cand_j))}
    for i, j in zip(row_ind, col_ind):
        if j >= n_ihc:
            continue  # 哑列 = HE 细胞未匹配
        k = pair_lookup.get((i, j))
        if k is None:
            continue
        if dists[k] > max_dist or containment[k] < min_overlap:
            continue
        if scores[k] <= min_score:
            continue
        matched[i] = j
        match_info.append((i, j, float(dists[k]), float(containment[k]), float(scores[k])))
    return matched, match_info


def find_patch_stems(ihc_geo_files):
    """从 IHC geojson 文件名推出 stem 和染色类型。"""
    stems = []
    for f in ihc_geo_files:
        base = os.path.basename(f)
        if not base.endswith(".geojson"):
            continue
        stem = base[: -len(".geojson")]
        if "_IHC_" in stem:
            stem, stain = stem.rsplit("_IHC_", 1)
            stems.append((stem, stain, f))
    return stems


def main():
    args = parse_args()
    root = args.root
    he_dir = args.he_dir or os.path.join(root, "he")
    ihc_dir = args.ihc_dir or os.path.join(root, "ihc")
    he_geo_dir = args.he_geo_dir or os.path.join(root, "he_geo")
    ihc_geo_dir = args.ihc_geo_dir or os.path.join(root, "ihc_geo")
    out_dir = args.output_dir or os.path.join(root, "output_geojson")
    out_he_geo = os.path.join(out_dir, "he_geo")
    out_ihc_geo = os.path.join(out_dir, "ihc_geo")

    ihc_geo_files = sorted(glob.glob(os.path.join(ihc_geo_dir, "*.geojson")))
    if not ihc_geo_files:
        sys.exit(f"未找到 IHC geojson: {ihc_geo_dir}")

    jobs = find_patch_stems(ihc_geo_files)
    print(f"发现 {len(jobs)} 个 IHC patch（root={root}）")
    if args.dry_run:
        for stem, stain, ihc_geo in jobs:
            print(f"  [dry-run] stem={stem} stain={stain}")
            print(f"      he_tif   = {os.path.join(he_dir, stem + '.tif')}")
            print(f"      ihc_tif  = {os.path.join(ihc_dir, stem + '_IHC_tile_' + stain + '.tif')}")
            print(f"      he_geo   = {os.path.join(he_geo_dir, stem + '_HE.geojson')}")
            print(f"      ihc_geo  = {ihc_geo}")
        return

    total_pos = total_he_blue = 0
    for stem, stain, ihc_geo_path in jobs:
        he_geo_path = os.path.join(he_geo_dir, stem + "_HE.geojson")
        he_tif_path = os.path.join(he_dir, stem + ".tif")
        ihc_tif_path = os.path.join(ihc_dir, f"{stem}_IHC_tile_{stain}.tif")
        missing = [p for p in (he_geo_path, he_tif_path, ihc_tif_path) if not os.path.exists(p)]
        if missing:
            print(f"[跳过] {stem} 缺少文件: {', '.join(missing)}")
            continue

        # ---------- 步骤 1：IHC DAB 阳性判定 ----------
        ihc_img = tifffile.imread(ihc_tif_path)
        if ihc_img.ndim == 2:
            ihc_img = np.stack([ihc_img] * 3, axis=-1)
        if ihc_img.shape[2] > 3:
            ihc_img = ihc_img[..., :3]
        if ihc_img.dtype != np.uint8:
            ihc_img = np.clip(ihc_img, 0, 255).astype(np.uint8)
        dab = rgb2hed(ihc_img)[..., 2]

        ihc_data = load_json(ihc_geo_path)
        he_data = load_json(he_geo_path)

        n_pos = n_neg = n_unmeasurable = 0
        pos_rings = []
        for feat in ihc_data.get("features", []):
            ring = polygon_ring(feat)
            if ring is None:
                n_unmeasurable += 1
                continue
            mean_dab, n_px = cell_mean_dab(dab, ring)
            if mean_dab is None:
                n_unmeasurable += 1   # patch 外 / 无有效像素，保持原色
                continue
            if mean_dab >= args.dab_threshold:
                if args.distinct_names:
                    set_classification(feat, name=args.ihc_pos_name, rgb=RED)
                else:
                    set_classification(feat, rgb=RED)
                n_pos += 1
                pos_rings.append(ring)
            else:
                set_classification(feat, rgb=GREEN)
                n_neg += 1

        # ---------- 步骤 2：HE 侧一对一匹配着色 ----------
        ihc_polys = [make_shapely(r) for r in pos_rings]
        he_polys, he_rings = [], []
        for feat in he_data.get("features", []):
            ring = polygon_ring(feat)
            he_rings.append(ring)
            he_polys.append(make_shapely(ring) if ring is not None else None)

        valid_he = [(i, p) for i, p in enumerate(he_polys) if p is not None]
        matched, match_info = match_one_to_one(
            [p for _, p in valid_he], ihc_polys,
            args.max_dist, args.w_dist, args.w_overlap, args.min_overlap, args.min_score,
        )
        he_blue = 0
        matched_orig = set()
        for local_i in matched:
            he_feat = he_data["features"][valid_he[local_i][0]]
            matched_orig.add(valid_he[local_i][0])
            if args.distinct_names:
                set_classification(he_feat, name=args.he_pos_name, rgb=RED)
            else:
                set_classification(he_feat, rgb=RED)
            he_blue += 1

        # 未匹配的 HE 细胞统一改为亮黄 [255,234,0]（#ffea00），避免与强阳性红混淆
        for idx, feat in enumerate(he_data["features"]):
            if idx in matched_orig:
                continue
            if args.distinct_names:
                set_classification(feat, name="HE", rgb=HE_YELLOW)
            else:
                set_classification(feat, rgb=HE_YELLOW)

        # ---------- 写出 ----------
        out_ihc_path = os.path.join(out_ihc_geo, os.path.basename(ihc_geo_path))
        out_he_path = os.path.join(out_he_geo, os.path.basename(he_geo_path))
        save_json(ihc_data, out_ihc_path)
        save_json(he_data, out_he_path)

        total_pos += n_pos
        total_he_blue += he_blue
        dists = [m[2] for m in match_info]
        dist_str = f"匹配距离 mean={np.mean(dists):.2f}px max={np.max(dists):.2f}px" if dists else "无匹配"
        n_he = len(he_data.get("features", []))
        print(f"[完成] {stem} ({stain}): IHC 阳性 {n_pos}/{n_pos + n_neg + n_unmeasurable}"
              f"（不可测 {n_unmeasurable}），HE 变蓝 {he_blue}/{n_he}，{dist_str}")
        print(f"        -> {out_ihc_path}")
        print(f"        -> {out_he_path}")

    print(f"\n全部完成：IHC 阳性合计 {total_pos}，HE 变蓝合计 {total_he_blue}")
    print(f"输出目录: {out_dir}")


if __name__ == "__main__":
    main()
