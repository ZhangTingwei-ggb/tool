#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""compute_metrics.py

根据 run_infer_tile.py 的推理输出 + 标注 GT PNG,计算评价指标。

推理输出结构(output_dir 里会有):
    nuclei_mat/{名字}.mat    {'inst_map': HxW, 'type', 'id', 'type_map'}
    gland_mat/{名字}.mat
    lumen_mat/{名字}.mat
    pclass_mat/{名字}.mat    {'pclass': HxW}

GT PNG: 与输入 tile 同名、同尺寸。
  - nuclei/gland/lumen: 每个实例一个 id 的 grayscale 图(0=背景)
  - tissue:             每个组织类别一个 id 的 grayscale 图

指标:
  - 实例级任务(nuclei/gland/lumen): 前景 Dice / IoU  +  Panoptic PQ/SQ/RQ
  - 组织任务(tissue):               每类 Dice / IoU + mDice / mIoU

用法:
    python3 compute_metrics.py --pred_dir=infer_dataset/output_tile/xxx \\
                               --gt_dir=/path/to/gt_pngs --task=nuclei
    python3 compute_metrics.py --pred_dir=infer_dataset/output_tile/xxx \\
                               --gt_dir=/path/to/gt_pngs --task=tissue
产出: 同名 CSV 打印到屏幕 + 写入 pred_dir/metrics_<task>.csv
"""

import os
import glob
import csv
import argparse
import scipy.io as sio
from scipy.ndimage import distance_transform_edt
import numpy as np
import cv2

TISSUE_TYPES = ["background", "abnormal_epi", "normal_epi", "inflammatory",
                "muscle", "stroma", "debris", "mucous", "adipose"]
IGNORE_LABEL = 255

SUB_DIRECTORY = {
    "nuclei": ("nuclei_mat", "inst_map"),
    "gland":  ("gland_mat", "inst_map"),
    "lumen":  ("lumen_mat", "inst_map"),
    "tissue": ("pclass_mat", "pclass"),
}

F1, G1 = "-.-", "-.-".replace("-", "")  # placeholder, unused


# ----------------------------------------------------------------- metrics
def foreground_dice_iou(pred, gt):
    """pred/gt: 前景>0 的 map,返回 前景 Dice, IoU."""
    pf = (pred > 0).astype(np.int32)
    gf = (gt > 0).astype(np.int32)
    inter = (pf & gf).sum()
    dice = 2 * inter / (pf.sum() + gf.sum() + 1e-8)
    iou = inter / ((pf | gf).sum() + 1e-8)
    return dice, iou


def per_class_dice_iou(pred, gt, labels=TISSUE_TYPES):
    """每类的 Dice/IoU; pred/gt 为类别 map,编号对应 labels 下标."""
    rows = []
    max_id = max(int(pred.max()), int(gt.max()))
    for c in range(1, max_id + 1):
        if not (np.any(pred == c) or np.any(gt == c)):
            continue
        inter = ((pred == c) & (gt == c)).sum()
        union = ((pred == c) | (gt == c)).sum()
        dice = 2 * inter / ((pred == c).sum() + (gt == c).sum() + 1e-8)
        iou = inter / (union + 1e-8)
        nm = labels[c] if c < len(labels) else "class%d" % c
        rows.append([nm, dice, iou, int((pred == c).sum()), int((gt == c).sum())])
    return rows


def hd95_binary(pred_bin, gt_bin):
    """95% Hausdorff distance for binary masks. Returns np.nan if one side empty."""
    pred_bin = np.asarray(pred_bin, dtype=bool)
    gt_bin = np.asarray(gt_bin, dtype=bool)

    if (not pred_bin.any()) and (not gt_bin.any()):
        return 0.0
    if (not pred_bin.any()) or (not gt_bin.any()):
        return np.nan

    def boundary(mask):
        m = mask.astype(np.uint8)
        kernel = np.ones((3, 3), dtype=np.uint8)
        dil = cv2.dilate(m, kernel, iterations=1)
        ero = cv2.erode(m, kernel, iterations=1)
        return (dil > ero).astype(bool)

    pred_edge = boundary(pred_bin)
    gt_edge = boundary(gt_bin)

    d1 = distance_transform_edt(~gt_edge)[pred_edge]
    d2 = distance_transform_edt(~pred_edge)[gt_edge]
    d = np.concatenate([d1.ravel(), d2.ravel()]) if d1.size or d2.size else np.array([0.0])
    return float(np.percentile(d, 95))


def per_class_hd95(pred, gt, labels=TISSUE_TYPES):
    """每类的 95% Hausdorff Distance. 返回 {class_name: hd95}."""
    rows = []
    max_id = max(int(pred.max()), int(gt.max()))
    for c in range(1, max_id + 1):
        if not (np.any(pred == c) or np.any(gt == c)):
            continue
        nm = labels[c] if c < len(labels) else "class%d" % c
        hd95 = hd95_binary(pred == c, gt == c)
        rows.append([nm, hd95, int((pred == c).sum()), int((gt == c).sum())])
    return rows


def panoptic_quality(pred, gt):
    """简化版 Panoptic Quality: PQ = Sum IoU / (0.5*(TP + FP + FN)).

    pred/gt: 实例 id map. 返回 pq, sq, rq, 及匹配合计.
    """
    eps = 1e-8
    pred_ids = sorted(set(pred[pred > 0].ravel().tolist()))
    gt_ids = sorted(set(gt[gt > 0].ravel().tolist()))
    tp_from_p = {}
    for pi in pred_ids:
        mask = pred == pi
        overlap = np.bincount(gt[mask].ravel(), minlength=int(gt.max()) + 1)
        gi = int(overlap.argmax())
        if gi > 0:
            iou = overlap[gi] / float(((gt == gi) | mask).sum() + eps)
            if iou > 0.5:
                tp_from_p[pi] = (gi, iou)
    matched_gt = {g for g, _ in tp_from_p.values()}
    tp = len(tp_from_p)
    fp = len(pred_ids) - tp
    fn = len(gt_ids) - len(matched_gt)
    sq = sum(i for _, i in tp_from_p.values()) / (tp + eps)
    rq = tp / (tp + 0.5 * (fp + fn) + eps)
    pq = sq * rq
    return pq, sq, rq


def ignore_unknown_pixels(pred, gt, ignore_label=IGNORE_LABEL):
    """将 ignore_label（默认 255）置零并从计算中剔除。"""
    pred = np.asarray(pred, dtype=np.int32)
    gt = np.asarray(gt, dtype=np.int32)
    valid = (pred != ignore_label) & (gt != ignore_label)
    pred2 = pred.copy()
    gt2 = gt.copy()
    pred2[~valid] = 0
    gt2[~valid] = 0
    return pred2, gt2


# ----------------------------------------------------------------- loaders
def load_pred_map(pred_dir, name, task):
    sub, mkey = SUB_DIRECTORY[task]
    p = os.path.join(pred_dir, sub, name + ".mat")
    if not os.path.isfile(p):
        return None, p
    d = sio.loadmat(p)
    m = d.get(mkey)
    if m is None:  # 兜底: 取第一个2D数组
        for v in d.values():
            if isinstance(v, np.ndarray) and v.ndim == 2:
                m = v
                break
    return (None if m is None else np.asarray(m, dtype=np.int32)), p


def load_gt_map(gt_path):
    """GT PNG -> int map. 同名同尺寸."""
    if gt_path.lower().endswith(".mat"):
        d = sio.loadmat(gt_path)
        for k in ("inst_map", "pclass"):
            if k in d:
                return np.asarray(d[k], dtype=np.int32)
        return None
    im = cv2.imread(gt_path, cv2.IMREAD_UNCHANGED)
    if im is None:
        return None
    if im.ndim == 3:
        im = im[:, :, :1]
    return im.astype(np.int32)


# ------------------------------------------------------------------ driver
def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--pred_dir", required=True,
                    help="run_infer_tile.py 的 --output_dir")
    ap.add_argument("--gt_dir", required=True, help="GT PNG 所在目录")
    ap.add_argument("--gt_ext", default=".png", help="GT 后缀 [default: .png]")
    ap.add_argument("--task", required=True,
                    choices=["nuclei", "gland", "lumen", "tissue"],
                    help="nuclei/gland/lumen => 实例级(前景Dice+PQ)\n"
                         "tissue => 组织分类(每类Dice+mDice)")
    args = ap.parse_args()

    sub, _ = SUB_DIRECTORY[args.task]
    mat_dir = os.path.join(args.pred_dir, sub)
    if not os.path.isdir(mat_dir):
        raise SystemExit("[error] 找不到 %s (先跑 run_infer_tile.py)" % mat_dir)

    names = sorted(os.path.splitext(os.path.basename(p))[0]
                   for p in glob.glob(os.path.join(mat_dir, "*.mat")))
    if not names:
        raise SystemExit("[error] %s 里没有 .mat" % mat_dir)

    is_tissue = args.task == "tissue"
    rows_all, class_rows = [], []
    dice_list, iou_list, hd95_list = [], [], []

    total_tiles = len(names)
    for idx, name in enumerate(names, start=1):
        print("[progress] %d/%d processing %s" % (idx, total_tiles, name))
        pred, pred_path = load_pred_map(args.pred_dir, name, args.task)
        if pred is None:
            print("[warn] 预测解析失败: %s" % pred_path)
            continue
        gt_path = os.path.join(args.gt_dir, name + args.gt_ext)
        gt = load_gt_map(gt_path)
        if gt is None:
            print("[warn] GT 缺失: %s" % gt_path)
            continue
        if gt.shape[:2] != pred.shape[:2]:
            print("[warn] 尺寸不匹配 %s: pred=%s gt=%s, 跳过" %
                  (name, pred.shape, gt.shape))
            continue

        pred, gt = ignore_unknown_pixels(pred, gt)

        if is_tissue:
            rows = per_class_dice_iou(pred, gt)
            hd_rows = per_class_hd95(pred, gt)
            md = np.mean([r[1] for r in rows]) if rows else 0.0
            mi = np.mean([r[2] for r in rows]) if rows else 0.0
            finite_hd = [r[1] for r in hd_rows if np.isfinite(r[1])]
            mhd = float(np.mean(finite_hd)) if finite_hd else 0.0
            rows_all.append([name, round(md, 4), round(mi, 4), round(mhd, 4)])
            dice_list.append(md)
            iou_list.append(mi)
            hd95_list.append(mhd)
            for nm, d, i, pp, gg in rows:
                hd = next((h[1] for h in hd_rows if h[0] == nm), np.nan)
                class_rows.append([name, nm, round(d, 4), round(i, 4), round(hd, 4) if np.isfinite(hd) else np.nan, pp, gg])
        else:
            pq, sq, rq = panoptic_quality(pred, gt)
            dice, iou = foreground_dice_iou(pred, gt)
            rows_all.append([name, round(pq, 4), round(sq, 4), round(rq, 4),
                             round(dice, 4), round(iou, 4)])
            dice_list.append(dice)
            iou_list.append(iou)

        print("[progress] %d/%d finished %s" % (idx, total_tiles, name))

    if not rows_all:
        raise SystemExit("没有可计算的 tile")

    # 写 CSV
    out_csv = os.path.join(args.pred_dir, "metrics_%s.csv" % args.task)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        if is_tissue:
            w.writerow(["tile", "mDice", "mIoU", "mHD95"])
            w.writerows(rows_all)
            w.writerow(["MEAN", round(float(np.mean(dice_list)), 4),
                        round(float(np.mean(iou_list)), 4),
                        round(float(np.mean([x for x in hd95_list if np.isfinite(x)])), 4) if hd95_list and any(np.isfinite(hd95_list)) else 0.0])
            w.writerow([])
            w.writerow(["tile", "class", "Dice", "IoU", "HD95", "pred_pix", "gt_pix"])
            w.writerows(class_rows)
        else:
            w.writerow(["tile", "PQ", "SQ", "RQ", "fgDice", "fgIoU"])
            w.writerows(rows_all)
            w.writerow(["MEAN", round(float(np.mean([r[1] for r in rows_all])), 4),
                        round(float(np.mean([r[2] for r in rows_all])), 4),
                        round(float(np.mean([r[3] for r in rows_all])), 4),
                        round(float(np.mean(dice_list)), 4),
                        round(float(np.mean(iou_list)), 4)])

    # 屏幕输出
    sep = "=" * 66
    print(sep)
    print("task=%s  tiles=%d  csv=%s" % (args.task, len(rows_all), out_csv))
    print(sep)
    if is_tissue:
        print("class                Dice     IoU     HD95     (全部tile均值)")
        acc = {}
        acc_hd = {}
        for _, nm, d, i, h, _, _ in class_rows:
            acc.setdefault(nm, []).append((d, i))
            if np.isfinite(h):
                acc_hd.setdefault(nm, []).append(h)
        for nm in sorted(acc):
            ds = [x[0] for x in acc[nm]]
            is_ = [x[1] for x in acc[nm]]
            hdv = np.mean(acc_hd.get(nm, [np.nan])) if nm in acc_hd else np.nan
            print("%-18s %.4f   %.4f   %.4f   (n=%d)" %
                  (nm, np.mean(ds), np.mean(is_), hdv if np.isfinite(hdv) else 0.0, len(ds)))
        print("\nmDice=%.4f  mIoU=%.4f  mHD95=%.4f" %
              (np.mean(dice_list), np.mean(iou_list), np.mean([x for x in hd95_list if np.isfinite(x)]) if hd95_list and any(np.isfinite(hd95_list)) else 0.0))
    else:
        for r in rows_all:
            print("  %-24s PQ=%.4f  SQ=%.4f  RQ=%.4f  Dice=%.4f  IoU=%.4f" %
                  (r[0], r[1], r[2], r[3], r[4], r[5]))
        n = len(rows_all)
        print("\n  mean  PQ=%.4f  SQ=%.4f  RQ=%.4f  fgDice=%.4f  fgIoU=%.4f" %
              (np.mean([r[1] for r in rows_all]),
               np.mean([r[2] for r in rows_all]),
               np.mean([r[3] for r in rows_all]),
               np.mean(dice_list), np.mean(iou_list)))
    print(sep)


if __name__ == "__main__":
    main()