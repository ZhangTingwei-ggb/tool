#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""HE 肿瘤细胞优先筛选 IHC + IHC DAB 阳性判定 + 结果回标 HE。

用途
----
输入：HE / IHC patch 原图（已配准） + 对应的 QuPath 细胞核分割 GeoJSON
（he_geo 里的细胞全部视为肿瘤细胞；IHC 标注分类为 IHC / 绿色 [0,255,0]）。

默认流程（--match-mode he-first）
--------------------------------
先判断"是不是肿瘤细胞"，再判断"是不是阳性"，顺序不能反：

  1. 以 HE 肿瘤细胞为参考，逐个检查 IHC 分割细胞是否与某个 HE 肿瘤细胞
     空间匹配（质心距离 + containment 打分，多对一投票，不受一对一名额
     限制）。**未匹配上 HE 的 IHC 分割细胞直接从输出 GeoJSON 中删除**，
     不参与后续任何判定。
  2. 只对保留下来的 IHC 细胞做 DAB 判定：IHC 图经 rgb2hed 反卷积取 DAB
     通道，算多边形内平均光密度 OD；OD >= --dab-threshold（默认 0.02）
     判为阳性（红 [239,68,68]），否则阴性（绿 [0,255,0]）。
     同一颗核被切成多个碎块时，先按 --cluster-dist / --cluster-gap /
     --cluster-min-overlap 合并成核簇，簇内按 --cluster-pos-mode（默认 max）
     聚合 DAB，避免碎块被稀释后跌破阈值造成假阴性。
  3. HE 着色跟随匹配上的 IHC：该 HE 肿瘤细胞匹配到的任一 IHC 为阳性则置红
     [239,68,68]，只匹配到阴性 IHC 则置绿 [0,255,0]，完全没匹配上 IHC 的
     HE 肿瘤细胞置亮黄 [255,234,0]（#ffea00）。

匹配打分（各模式通用）
    - 候选对：质心距离 <= --max-dist（默认 20 像素）；
    - 重叠度：containment = 交集面积 / min(面积A, 面积B)；
    - score = w_dist * (1 - dist/max_dist) + w_overlap * containment
      （默认两项各 0.5，可用 --w-dist / --w-overlap 调）；
    - 门槛 --min-score（默认 0.25），低于门槛不算匹配上。

其它模式（仅供对比，先判 DAB 再匹配）
    vote：多对一投票，不受一对一名额限制；
    cluster：先合并同核碎块再做簇级一对一（可能反而减少阳性）；
    one-to-one：旧的逐细胞严格一对一。
    这些模式不会删除 IHC 细胞。

只改 classification.color / name（he-first 模式还会删除未匹配 HE 的 IHC 细胞，
即从输出 IHC GeoJSON 中移除对应 feature）；不修改保留细胞的形状、坐标及其它属性。
--viewer-metrics 模式同样只保留匹配 HE 的 IHC 细胞，但不写死颜色，而是输出
每个细胞的单核平均 DAB 供 image_view 拖动阈值实时着色（不使用簇级 max 聚合，
避免相邻细胞互相污染）。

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
      --root /media/linjiatai/086399513677BED71/zhang/dataset/20260924_gd_he_ihc/test4/image2 \
      --dry-run
      
      
  # 正式运行
/home/linjiatai/miniforge3/envs/core/bin/python ihc_dab_match.py \
    --root /media/linjiatai/086399513677BED71/zhang/dataset/20260924_gd_he_ihc/test4/image2 \
    --dab-threshold 0.015

/home/linjiatai/miniforge3/envs/core/bin/python ihc_dab_match.py \
    --root /media/linjiatai/086399513677BED71/zhang/dataset/20260924_gd_he_ihc/test4/image2 \
    --viewer-metrics

    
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
VIEWER_METRICS_VERSION = 4  # 4 = 两边都带匹配关系 + DAB（HE 继承匹配 IHC 的 DAB 最大值）


# ---------------------------------------------------------------- 工具函数

def parse_args():
    p = argparse.ArgumentParser(description="HE 肿瘤细胞优先筛选 IHC + IHC DAB 阳性判定 + 结果回标 HE")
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
    p.add_argument("--match-mode", choices=["he-first", "vote", "cluster", "one-to-one"],
                   default="he-first",
                   help="he-first=默认：he_geo 全部视为肿瘤细胞，先用它筛选 IHC（未匹配的 IHC 删除），"
                        "再只对保留的 IHC 判 DAB 阴阳，HE 颜色跟随匹配结果；"
                        "vote/cluster/one-to-one=旧的先判 DAB 再匹配流程（对比用）")
    p.add_argument("--cluster-dist", type=float, default=None,
                   help="同模态内合并碎块的质心距离上限（默认 0.6*max_dist，即 12px）")
    p.add_argument("--cluster-min-overlap", type=float, default=0.15,
                   help="质心较远但重叠率达到该值时仍合并为同核簇（默认 0.15）")
    p.add_argument("--cluster-gap", type=float, default=3.0,
                   help="碎块间边界距离 <= 该值时也合并（默认 3px，watershed 切出的碎块通常相接）")
    p.add_argument("--cluster-pos-mode", choices=["max", "mean"], default="max",
                   help="簇内 DAB 聚合方式：max=任一碎块阳性即整簇阳性（默认，避免碎块稀释）；"
                        "mean=按像素数加权平均")
    p.add_argument("--no-rescue", dest="rescue", action="store_false",
                   help="仅 cluster 模式：关闭匹配后的重叠救援（默认开启）")
    p.add_argument("--rescue-min-overlap", type=float, default=0.05,
                   help="救援时阳性 IHC 簇与未匹配 HE 簇的最小 containment（默认 0.05）")
    p.add_argument("--no-distinct-names", dest="distinct_names", action="store_false",
                   help="不改 classification.name，只改 color（QuPath 里会和原来一样全绿/全红）")
    p.add_argument("--ihc-pos-name", default="IHC: Positive",
                   help="阳性 IHC 细胞的分类名（默认 'IHC: Positive'，QuPath 派生分类格式）")
    p.add_argument("--he-pos-name", default="HE: Positive",
                   help="匹配上的 HE 细胞的分类名（默认 'HE: Positive'）")
    p.add_argument("--dry-run", action="store_true", help="只打印会处理哪些 patch，不写文件")
    p.add_argument("--viewer-metrics", action="store_true",
                   help="image_view 模式：只保留与 HE 肿瘤细胞匹配的 IHC 细胞，不写死分类颜色，"
                        "把每个细胞的 DAB 指标与 HE↔IHC 匹配关系写入 GeoJSON 属性，"
                        "直接覆盖 <root>/{ihc_geo,he_geo}/ 里的原始版本，供前端拖动阈值实时着色")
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
    if ring is None or len(ring) < 3:
        return None
    poly = Polygon(np.asarray(ring, dtype=np.float64))
    if poly.is_empty:
        return None
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty:
        return None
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


def match_vote(he_polys, ihc_polys, max_dist, w_dist, w_overlap, min_overlap, min_score):
    """多对一投票：每个 HE 细胞只要有一个合格的阳性 IHC 细胞就判阳性。

    与 Hungarian 不同，这里没有“一个 IHC 只能点亮一个 HE”的名额限制：
    IHC 切成多块时可以共同投票给同一个 HE 细胞，一个 IHC 阳性细胞也可以
    点亮同核的多个 HE 碎块。因此本模式的 HE 阳性集合一定包含一对一模式的
    匹配结果，只增不减，专治分割数量不一致造成的假阴性。
    返回 (red_he_local_indices, info)，info 中只保留每个 HE 的最佳证据。
    """
    n_he, n_ihc = len(he_polys), len(ihc_polys)
    if n_he == 0 or n_ihc == 0:
        return set(), []

    he_cent = np.array([p.centroid.coords[0] for p in he_polys])
    ihc_cent = np.array([p.centroid.coords[0] for p in ihc_polys])
    pairs = cKDTree(ihc_cent).query_ball_point(he_cent, r=max_dist)
    cand_i, cand_j = [], []
    for i, js in enumerate(pairs):
        for j in js:
            cand_i.append(i)
            cand_j.append(j)
    if not cand_i:
        return set(), []

    cand_i = np.array(cand_i, dtype=np.int64)
    cand_j = np.array(cand_j, dtype=np.int64)
    dists = np.linalg.norm(he_cent[cand_i] - ihc_cent[cand_j], axis=1)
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

    ok = (dists <= max_dist) & (containment >= min_overlap) & (scores > min_score)
    red = {int(i) for i in cand_i[ok]}

    best = {}  # he_idx -> (score, ihc_idx, dist, containment)
    for k in np.flatnonzero(ok):
        i = int(cand_i[k])
        if i not in best or scores[k] > best[i][0]:
            best[i] = (float(scores[k]), int(cand_j[k]), float(dists[k]), float(containment[k]))
    info = [(i, v[1], v[2], v[3], v[0]) for i, v in best.items()]
    return red, info


def color_ihc_cells(ihc_records, red_indices, distinct, pos_name):
    """按阳性下标集合给 IHC 细胞着色；无有效轮廓的保持原色。"""
    for k, rec in enumerate(ihc_records):
        if rec["poly"] is None:
            continue
        if k in red_indices:
            if distinct:
                set_classification(rec["feat"], name=pos_name, rgb=RED)
            else:
                set_classification(rec["feat"], rgb=RED)
        else:
            set_classification(rec["feat"], rgb=GREEN)


def color_he_cells(he_records, red_indices, distinct, pos_name):
    """按阳性（原始）下标集合给 HE 细胞着色；未匹配的一律亮黄。"""
    for k, rec in enumerate(he_records):
        if k in red_indices:
            if distinct:
                set_classification(rec["feat"], name=pos_name, rgb=RED)
            else:
                set_classification(rec["feat"], rgb=RED)
        else:
            if distinct:
                set_classification(rec["feat"], name="HE", rgb=HE_YELLOW)
            else:
                set_classification(rec["feat"], rgb=HE_YELLOW)


def cluster_indices(polys, merge_dist, min_overlap, gap_dist):
    """把同一模态内“同一颗细胞核被切碎”的碎块聚成一簇（并查集）。

    合并条件（满足任一即可）：
      1. 质心距离 <= merge_dist；
      2. 边界距离 <= gap_dist（watershed 切出的碎块几乎总是相接/相邻）；
      3. 两者相交且交集面积 / min(面积) >= min_overlap。

    返回 list[list[int]]，每项是该簇内的原始下标。不同簇之间不会合并，
    所以相邻但独立的两个细胞核（质心通常 >= 一个核直径）不会被误并。
    """
    n = len(polys)
    if n == 0:
        return []
    cents = np.array([p.centroid.coords[0] for p in polys], dtype=np.float64)
    parent = list(range(n))
    # 只遍历邻近对，避免大 patch（~2000 细胞）上做 O(n^2) 的 shapely 调用
    near_pairs = cKDTree(cents).query_pairs(3.0 * merge_dist, output_type="ndarray")

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    for i, j in near_pairs:
        i, j = int(i), int(j)
        if float(np.hypot(*(cents[i] - cents[j]))) <= merge_dist:
            union(i, j)
            continue
        if polys[i].distance(polys[j]) <= gap_dist:
            union(i, j)
            continue
        inter = polys[i].intersection(polys[j]).area
        if inter <= 0:
            continue
        if inter / max(min(polys[i].area, polys[j].area), 1e-9) >= min_overlap:
            union(i, j)

    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())


def cluster_union(polys):
    """求一簇细胞核的并集多边形，用于簇级几何匹配。"""
    if len(polys) == 1:
        return polys[0]
    return shapely.union_all(polys)


def rescue_overlapping_he(ihc_cpolys, pos_cids, he_cpolys,
                          already_red, min_overlap):
    """给“与阳性 IHC 簇实际重叠、但未被指派”的 HE 簇补阳性。

    只在几何上确有交集时才救援，避免把附近无关的 HE 细胞误判为阳性。
    返回 {he_cluster_idx: ihc_cluster_idx}。
    """
    rescued = {}
    for cid in pos_cids:
        ipoly = ihc_cpolys[cid]
        best_h, best_s = None, 0.0
        for hc, hpoly in enumerate(he_cpolys):
            if hc in already_red:
                continue
            inter = ipoly.intersection(hpoly).area
            if inter <= 0:
                continue
            s = inter / max(min(ipoly.area, hpoly.area), 1e-9)
            if s > best_s:
                best_h, best_s = hc, s
        if best_h is not None and best_s >= min_overlap:
            rescued[best_h] = cid
            already_red.add(best_h)
    return rescued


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


def export_viewer_metrics(args):
    """Export DAB metrics for image_view without baking colors.

    IHC nuclei are filtered to those matched to HE tumor cells (same he-first
    rule as the judged output), so non-tumor annotations do not reach the
    viewer. Both sides carry matching + DAB so they can be graded together:
      IHC: pathoalign_dab          mean DAB OD inside that nucleus
           pathoalign_matched_he   names of the HE nuclei it matched
      HE : pathoalign_matched_ihc  names of the IHC nuclei it matched
           pathoalign_dab          max DAB among its matched IHC nuclei
                                   (HE has no DAB of its own; inherited)
    The browser can then re-threshold and recolor both sides instantly.

    Grading uses the per-nucleus mean, not a cluster aggregate: merging nearby
    nuclei and taking the maximum let pale cells inherit a dark neighbour's
    value, which inverted the visual ordering.
    """
    root = args.root
    he_dir = args.he_dir or os.path.join(root, "he")
    ihc_dir = args.ihc_dir or os.path.join(root, "ihc")
    he_geo_dir = args.he_geo_dir or os.path.join(root, "he_geo")
    ihc_geo_dir = args.ihc_geo_dir or os.path.join(root, "ihc_geo")
    # 直接把匹配+DAB 后的 geojson 写回切片目录的 he_geo/、ihc_geo/，
    # 覆盖 batch_cut 生成的原始未匹配版本；不再额外生成 viewer_geo/。
    out_dir = args.output_dir or root
    out_he_geo = os.path.join(out_dir, "he_geo")
    out_ihc_geo = os.path.join(out_dir, "ihc_geo")

    ihc_geo_files = sorted(glob.glob(os.path.join(ihc_geo_dir, "*.geojson")))
    if not ihc_geo_files:
        sys.exit(f"未找到 IHC geojson: {ihc_geo_dir}")

    jobs = find_patch_stems(ihc_geo_files)
    print(f"viewer 指标导出：发现 {len(jobs)} 个 IHC patch")
    print(f"匹配模式={args.match_mode}，按单核平均 DAB 分级")

    done = 0
    for stem, stain, ihc_geo_path in jobs:
        he_geo_path = os.path.join(he_geo_dir, stem + "_HE.geojson")
        he_tif_path = os.path.join(he_dir, stem + ".tif")
        ihc_tif_path = os.path.join(ihc_dir, f"{stem}_IHC_tile_{stain}.tif")
        missing = [p for p in (he_geo_path, he_tif_path, ihc_tif_path) if not os.path.exists(p)]
        if missing:
            print(f"[跳过] {stem} 缺少文件: {', '.join(missing)}")
            continue

        ihc_img = tifffile.imread(ihc_tif_path)
        if ihc_img.ndim == 2:
            ihc_img = np.stack([ihc_img] * 3, axis=-1)
        if ihc_img.shape[2] > 3:
            ihc_img = ihc_img[..., :3]
        if ihc_img.dtype != np.uint8:
            ihc_img = np.clip(ihc_img, 0, 255).astype(np.uint8)
        dab = rgb2hed(ihc_img)[..., 2]

        ihc_data = load_json(ihc_geo_path)
        # 就地覆盖后，重复运行不能把已过滤的 IHC 再过滤一次。
        # v4 标志：IHC 带 pathoalign_matched_he，有则跳过该 patch。
        first_props = ((ihc_data.get("features") or [{}])[0].get("properties") or {})
        if "pathoalign_matched_he" in first_props:
            print(f"[跳过] {stem} 已是 viewer-metrics v4，不重复过滤")
            continue
        he_data = load_json(he_geo_path)

        ihc_records = []
        for feat in ihc_data.get("features", []):
            ring = polygon_ring(feat)
            poly = make_shapely(ring) if ring is not None else None
            mean_dab, n_px = cell_mean_dab(dab, ring) if ring is not None else (None, 0)
            ihc_records.append({"feat": feat, "poly": poly, "dab": mean_dab, "npx": n_px})

        he_records = []
        for feat in he_data.get("features", []):
            ring = polygon_ring(feat)
            he_records.append({
                "feat": feat,
                "poly": make_shapely(ring) if ring is not None else None,
                "name": (feat.get("properties") or {}).get("name") or None,
            })

        valid_ihc = [k for k, rec in enumerate(ihc_records) if rec["poly"] is not None]
        valid_he = [k for k, rec in enumerate(he_records) if rec["poly"] is not None]

        # Per-nucleus mean DAB is the value the viewer grades on. Cluster-level
        # max aggregation merged adjacent independent nuclei and let a pale
        # nucleus inherit a dark neighbour's value, so it is no longer used for
        # per-cell display (the judge path still keeps its own aggregation).
        for local in valid_ihc:
            rec = ihc_records[local]
            props = rec["feat"].setdefault("properties", {})
            props["pathoalign_dab"] = (
                round(rec["dab"], 6) if rec["dab"] is not None else None
            )

        # HE <-> IHC matching (he-first vote, independent of threshold).
        _red_local, match_info = match_vote(
            [ihc_records[k]["poly"] for k in valid_ihc],
            [he_records[k]["poly"] for k in valid_he],
            args.max_dist, args.w_dist, args.w_overlap,
            args.min_overlap, args.min_score,
        )
        matched_by_he = {}
        matched_he_by_ihc = {}
        he_name = {k: ((he_records[k]["feat"].get("properties") or {}).get("name")
                       or f"feature-{k}") for k in valid_he}
        for i, j, _d, _c, _s in match_info:
            ihc_idx = valid_ihc[i]
            he_idx = valid_he[j]
            name = (ihc_records[ihc_idx]["feat"].get("properties") or {}).get("name")
            if not name:
                name = f"feature-{ihc_idx}"
            matched_by_he.setdefault(he_idx, []).append(name)
            matched_he_by_ihc.setdefault(ihc_idx, []).append(he_name[he_idx])
        for he_idx, names in matched_by_he.items():
            props = he_records[he_idx]["feat"].setdefault("properties", {})
            props["pathoalign_matched_ihc"] = names
        for ihc_idx, names in matched_he_by_ihc.items():
            props = ihc_records[ihc_idx]["feat"].setdefault("properties", {})
            props["pathoalign_matched_he"] = names

        # HE 细胞本身没有 DAB 可测，继承它匹配到的 IHC 细胞的 DAB。
        # 一个 HE 匹配多个 IHC 时取最大值，避免强阳性被平均稀释。
        dab_by_ihc_name = {}
        for idx, rec in enumerate(ihc_records):
            nm = ((rec["feat"].get("properties") or {}).get("name")
                  or f"feature-{idx}")
            dab_by_ihc_name[nm] = ((rec["feat"].get("properties") or {}).get("pathoalign_dab"))
        for he_idx, names in matched_by_he.items():
            dabs = [dab_by_ihc_name[n] for n in names
                    if dab_by_ihc_name.get(n) is not None]
            if dabs:
                props = he_records[he_idx]["feat"].setdefault("properties", {})
                props["pathoalign_dab"] = round(max(dabs), 6)

        # Keep only IHC nuclei matched to HE tumor cells, same as he-first
        # judging; non-tumor IHC annotations are removed from viewer_geo.
        kept_ihc = {valid_ihc[i] for i, _j, _d, _c, _s in match_info}
        n_removed_ihc = len(ihc_records) - len(kept_ihc)
        ihc_data["features"] = [
            rec["feat"] for idx, rec in enumerate(ihc_records) if idx in kept_ihc
        ]

        out_ihc_path = os.path.join(out_ihc_geo, os.path.basename(ihc_geo_path))
        out_he_path = os.path.join(out_he_geo, os.path.basename(he_geo_path))
        save_json(ihc_data, out_ihc_path)
        save_json(he_data, out_he_path)
        done += 1
        n_match = len(match_info)
        print(f"[完成] {stem} ({stain}): IHC 保留 {len(kept_ihc)}/{len(ihc_records)}"
              f"（删除未匹配 {n_removed_ihc}），"
              f"HE {len(he_records)} 个细胞，匹配 {n_match} 对")
        print(f"        -> {out_ihc_path}")
        print(f"        -> {out_he_path}")

    if done:
        with open(os.path.join(out_dir, "VERSION"), "w", encoding="utf-8") as fh:
            fh.write(str(VIEWER_METRICS_VERSION))

    print(f"\nviewer 指标导出完成：{done}/{len(jobs)} 个 patch，输出目录 {out_dir}")


def main():
    args = parse_args()
    if args.viewer_metrics:
        export_viewer_metrics(args)
        return
    root = args.root
    he_dir = args.he_dir or os.path.join(root, "he")
    ihc_dir = args.ihc_dir or os.path.join(root, "ihc")
    he_geo_dir = args.he_geo_dir or os.path.join(root, "he_geo")
    ihc_geo_dir = args.ihc_geo_dir or os.path.join(root, "ihc_geo")
    out_dir = args.output_dir or os.path.join(root, "output_geojson")
    out_he_geo = os.path.join(out_dir, "he_geo")
    out_ihc_geo = os.path.join(out_dir, "ihc_geo")

    cluster_dist = args.cluster_dist
    if cluster_dist is None:
        cluster_dist = 0.6 * args.max_dist
    if cluster_dist <= 0:
        cluster_dist = args.max_dist

    ihc_geo_files = sorted(glob.glob(os.path.join(ihc_geo_dir, "*.geojson")))
    if not ihc_geo_files:
        sys.exit(f"未找到 IHC geojson: {ihc_geo_dir}")

    jobs = find_patch_stems(ihc_geo_files)
    print(f"发现 {len(jobs)} 个 IHC patch（root={root}）")
    print(f"匹配模式={args.match_mode}" + (
        f"，cluster_dist={cluster_dist:.1f}px，簇阳性={args.cluster_pos_mode}，"
        f"重叠救援={'开' if args.rescue else '关'}"
        if args.match_mode == "cluster" else ""))
    if args.dry_run:
        for stem, stain, ihc_geo in jobs:
            print(f"  [dry-run] stem={stem} stain={stain}")
            print(f"      he_tif   = {os.path.join(he_dir, stem + '.tif')}")
            print(f"      ihc_tif  = {os.path.join(ihc_dir, stem + '_IHC_tile_' + stain + '.tif')}")
            print(f"      he_geo   = {os.path.join(he_geo_dir, stem + '_HE.geojson')}")
            print(f"      ihc_geo  = {ihc_geo}")
        return

    total_pos = total_he_blue = total_rescued = 0
    for stem, stain, ihc_geo_path in jobs:
        he_geo_path = os.path.join(he_geo_dir, stem + "_HE.geojson")
        he_tif_path = os.path.join(he_dir, stem + ".tif")
        ihc_tif_path = os.path.join(ihc_dir, f"{stem}_IHC_tile_{stain}.tif")
        missing = [p for p in (he_geo_path, he_tif_path, ihc_tif_path) if not os.path.exists(p)]
        if missing:
            print(f"[跳过] {stem} 缺少文件: {', '.join(missing)}")
            continue

        # ---------- 步骤 1：IHC DAB 阳性判定（逐细胞测量） ----------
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

        ihc_records = []
        for feat in ihc_data.get("features", []):
            ring = polygon_ring(feat)
            poly = make_shapely(ring) if ring is not None else None
            mean_dab, n_px = cell_mean_dab(dab, ring) if ring is not None else (None, 0)
            ihc_records.append({"feat": feat, "poly": poly, "dab": mean_dab, "npx": n_px})
        measurable = [k for k, r in enumerate(ihc_records)
                      if r["poly"] is not None and r["dab"] is not None]
        n_cell_pos = sum(1 for k in measurable if ihc_records[k]["dab"] >= args.dab_threshold)
        n_unmeasurable = sum(1 for r in ihc_records if r["dab"] is None)

        he_records = []
        for feat in he_data.get("features", []):
            ring = polygon_ring(feat)
            he_records.append({"feat": feat,
                               "poly": make_shapely(ring) if ring is not None else None})
        valid_he = [k for k, r in enumerate(he_records) if r["poly"] is not None]

        match_info = []
        rescued = {}
        n_ihc_clusters = n_he_clusters = n_pos_clusters = 0
        n_removed_ihc = 0
        report_pos, report_total, report_unmeas = n_cell_pos, len(measurable), n_unmeasurable

        if args.match_mode == "he-first":
            # ---------- HE 优先：先用 HE 肿瘤细胞筛 IHC，再判阴阳 ----------
            valid_ihc = [k for k, r in enumerate(ihc_records) if r["poly"] is not None]
            ihc_groups = cluster_indices([ihc_records[k]["poly"] for k in valid_ihc],
                                         cluster_dist, args.cluster_min_overlap, args.cluster_gap)
            ihc_cpos = []
            for g in ihc_groups:
                good = [(ihc_records[valid_ihc[k]]["dab"], ihc_records[valid_ihc[k]]["npx"])
                        for k in g if ihc_records[valid_ihc[k]]["dab"] is not None]
                if not good:
                    ihc_cpos.append(False)
                elif args.cluster_pos_mode == "max":
                    ihc_cpos.append(max(v for v, _ in good) >= args.dab_threshold)
                else:
                    den = sum(n for _, n in good) or 1
                    ihc_cpos.append(sum(v * n for v, n in good) / den >= args.dab_threshold)
            ihc_cell_pos = {valid_ihc[l]: ihc_cpos[c]
                            for c, g in enumerate(ihc_groups) for l in g}

            # 逐 IHC 细胞找最佳匹配的 HE 肿瘤细胞（he_geo 全部视为肿瘤）
            kept_local, match_info = match_vote(
                [ihc_records[k]["poly"] for k in valid_ihc],
                [he_records[k]["poly"] for k in valid_he],
                args.max_dist, args.w_dist, args.w_overlap, args.min_overlap, args.min_score,
            )
            ihc_to_he = {valid_ihc[i]: valid_he[j] for i, j, _d, _c, _s in match_info}
            kept = sorted(ihc_to_he)
            red_ihc = {k for k in kept if ihc_cell_pos.get(k, False)}
            green_ihc = set(kept) - red_ihc

            # IHC：只保留匹配上的细胞，阳性红 / 阴性绿
            for k in red_ihc:
                rec = ihc_records[k]
                if args.distinct_names:
                    set_classification(rec["feat"], name=args.ihc_pos_name, rgb=RED)
                else:
                    set_classification(rec["feat"], rgb=RED)
            for k in green_ihc:
                set_classification(ihc_records[k]["feat"], rgb=GREEN)
            ihc_data["features"] = [ihc_records[k]["feat"] for k in kept]

            # HE：跟随匹配上的 IHC（任一匹配 IHC 阳性即红），未匹配黄
            he_matched = set(ihc_to_he.values())
            he_pos = {h for k, h in ihc_to_he.items() if k in red_ihc}
            for k, rec in enumerate(he_records):
                if k in he_pos:
                    if args.distinct_names:
                        set_classification(rec["feat"], name=args.he_pos_name, rgb=RED)
                    else:
                        set_classification(rec["feat"], rgb=RED)
                elif k in he_matched:
                    set_classification(rec["feat"], rgb=GREEN)
                else:
                    if args.distinct_names:
                        set_classification(rec["feat"], name="HE", rgb=HE_YELLOW)
                    else:
                        set_classification(rec["feat"], rgb=HE_YELLOW)
            he_blue = len(he_pos)
            n_removed_ihc = len(ihc_records) - len(kept)
            report_pos, report_total = len(red_ihc), len(kept)
            report_unmeas = sum(1 for k in kept if ihc_records[k]["dab"] is None)

        else:
            # ---------- 旧流程：先判 DAB，再匹配（不删除 IHC） ----------
            # 2a：IHC 侧合并同核碎块，避免 DAB 被稀释
            if args.match_mode in ("vote", "cluster"):
                valid_ihc = [k for k, r in enumerate(ihc_records) if r["poly"] is not None]
                ihc_groups = cluster_indices([ihc_records[k]["poly"] for k in valid_ihc],
                                             cluster_dist, args.cluster_min_overlap, args.cluster_gap)
                ihc_cpolys = [cluster_union([ihc_records[valid_ihc[k]]["poly"] for k in g])
                              for g in ihc_groups]
                ihc_cpos = []
                for g in ihc_groups:
                    good = [(ihc_records[valid_ihc[k]]["dab"], ihc_records[valid_ihc[k]]["npx"])
                            for k in g if ihc_records[valid_ihc[k]]["dab"] is not None]
                    if not good:
                        ihc_cpos.append(False)
                    elif args.cluster_pos_mode == "max":
                        ihc_cpos.append(max(v for v, _ in good) >= args.dab_threshold)
                    else:
                        den = sum(n for _, n in good) or 1
                        ihc_cpos.append(sum(v * n for v, n in good) / den >= args.dab_threshold)
                pos_cids = [c for c, p in enumerate(ihc_cpos) if p]
                red_ihc_cells = {valid_ihc[l] for c in pos_cids for l in ihc_groups[c]}
                n_ihc_clusters, n_pos_clusters = len(ihc_groups), len(pos_cids)
            else:
                red_ihc_cells = {k for k in measurable
                                 if ihc_records[k]["dab"] >= args.dab_threshold}
            color_ihc_cells(ihc_records, red_ihc_cells, args.distinct_names, args.ihc_pos_name)

            # 2b：HE 侧着色
            if args.match_mode == "vote":
                red_local, match_info = match_vote(
                    [he_records[k]["poly"] for k in valid_he],
                    [ihc_records[k]["poly"] for k in red_ihc_cells],
                    args.max_dist, args.w_dist, args.w_overlap, args.min_overlap, args.min_score,
                )
                red_he = {valid_he[l] for l in red_local}
                color_he_cells(he_records, red_he, args.distinct_names, args.he_pos_name)
                he_blue = len(red_he)

            elif args.match_mode == "cluster":
                he_groups = cluster_indices([he_records[k]["poly"] for k in valid_he],
                                            cluster_dist, args.cluster_min_overlap, args.cluster_gap)
                he_cpolys = [cluster_union([he_records[valid_he[k]]["poly"] for k in g])
                             for g in he_groups]
                matched, match_info = match_one_to_one(
                    he_cpolys, [ihc_cpolys[c] for c in pos_cids],
                    args.max_dist, args.w_dist, args.w_overlap, args.min_overlap, args.min_score,
                )
                red_he_clusters = set(matched.keys())
                if args.rescue:
                    rescued = rescue_overlapping_he(
                        ihc_cpolys, pos_cids, he_cpolys, red_he_clusters, args.rescue_min_overlap,
                    )
                he_cluster_of = {valid_he[l]: c for c, g in enumerate(he_groups) for l in g}
                red_he = {valid_he[l] for l, c in he_cluster_of.items() if c in red_he_clusters}
                color_he_cells(he_records, red_he, args.distinct_names, args.he_pos_name)
                he_blue = len(red_he)
                n_he_clusters = len(he_groups)

            else:
                # 旧版：逐细胞严格一对一
                matched, match_info = match_one_to_one(
                    [he_records[k]["poly"] for k in valid_he],
                    [ihc_records[k]["poly"] for k in red_ihc_cells],
                    args.max_dist, args.w_dist, args.w_overlap, args.min_overlap, args.min_score,
                )
                red_he = {valid_he[l] for l in matched}
                color_he_cells(he_records, red_he, args.distinct_names, args.he_pos_name)
                he_blue = len(red_he)

        # ---------- 写出 ----------
        out_ihc_path = os.path.join(out_ihc_geo, os.path.basename(ihc_geo_path))
        out_he_path = os.path.join(out_he_geo, os.path.basename(he_geo_path))
        save_json(ihc_data, out_ihc_path)
        save_json(he_data, out_he_path)

        total_pos += report_pos
        total_he_blue += he_blue
        total_rescued += len(rescued)
        dists = [m[2] for m in match_info]
        dist_str = f"匹配距离 mean={np.mean(dists):.2f}px max={np.max(dists):.2f}px" if dists else "无匹配"
        n_he = len(he_data.get("features", []))
        line = (f"[完成] {stem} ({stain}): IHC 阳性 {report_pos}/{report_total}"
                f"（不可测 {report_unmeas}），HE 阳性 {he_blue}/{n_he}")
        if args.match_mode == "he-first":
            line += f"；IHC 未匹配删除 {n_removed_ihc}"
        elif args.match_mode == "cluster":
            line += (f"；核簇 IHC {n_ihc_clusters}（阳性 {n_pos_clusters}）/"
                     f"HE {n_he_clusters}，救援 {len(rescued)}")
        print(line + f"，{dist_str}")
        print(f"        -> {out_ihc_path}")
        print(f"        -> {out_he_path}")

    print(f"\n全部完成：IHC 阳性合计 {total_pos}，HE 阳性合计 {total_he_blue}"
          f"，重叠救援合计 {total_rescued}")
    print(f"输出目录: {out_dir}")

    viewer_dir = os.path.join(root, "viewer_geo")
    if os.path.isdir(viewer_dir):
        try:
            with open(os.path.join(viewer_dir, "VERSION"), encoding="utf-8") as fh:
                viewer_version = int(fh.read().strip())
        except (OSError, ValueError):
            viewer_version = 0
        if viewer_version < VIEWER_METRICS_VERSION:
            print(f"[提示] image_view 读取的是 {viewer_dir}，当前版本较旧；"
                  f"请加 --viewer-metrics 重新生成，或删除该目录后重跑 cut_patches.py")


if __name__ == "__main__":
    main()
