#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一键总控：肿瘤 mask 自动选点 -> 批量切 patch -> HE/IHC 匹配 + DAB 分级。

把原来的两步流程整合成一条命令，自动处理整个文件夹：

  1. 扫描数据目录，按文件名里的 ``<IHC>_to_<HE>`` 规则配对 HE/IHC，
     校验 HE 肿瘤 mask、HE HoVerNet dat、IHC cellpose dat 是否齐全；
  2. 读取 HE 肿瘤 mask，按不重叠网格（步长 = 核心边长 =
     tile-size x out-mpp，默认 1000px@0.5mpp = 500 um）统计每个核心的
     肿瘤像素占比，>= --tumor-ratio（默认 40%）的才保留，
     生成 batch_cut_he_ihc.py 的 CSV 坐标配置（替代原来手写的 15 个坐标）；
  3. 调用 batch_cut_he_ihc.py --config 切出 HE/IHC tif、HE/IHC geojson、
     肿瘤 mask png（--layout image，关预览、关 QuPath 校验，
     自带 .batch_state 断点续跑）；
  4. 对每个切片子目录调用 ihc_dab_match.py --viewer-metrics，
     输出 HE<->IHC 匹配关系 + 单核 DAB 指标（不写死阳性阈值，
     前端可拖阈值实时分级）。

数据目录默认（可用参数覆盖）：
  <data-root>/1.he/<HE stem>.svs|.tif          HE WSI
  <data-root>/2.reg_ihc/<IHC>_to_<HE>.tiff     配准后的 IHC
  <data-root>/3.cellpose_ihc/<IHC>_to_<HE>.dat IHC 细胞分割
  <data-root>/4.he_mask/tc_mask_tif/<HE>.tif   HE 肿瘤类别 mask（class 1 = 肿瘤）
  <data-root>/5.he_tumur_seg/dat/<HE>.dat      HoVerNet 肿瘤细胞分割

用法（需要 skimage/cv2/zarr/openslide 的环境，与 ihc_dab_match 一致）：
  PY=/home/linjiatai/miniforge3/envs/core/bin/python

  
  $PY run_mask_pipeline.py --check     # 只检查文件配对和完整性
  $PY run_mask_pipeline.py --dry-run   # 再加 mask 网格统计（每张切多少 patch）
  $PY run_mask_pipeline.py             # 全量跑
  $PY run_mask_pipeline.py --only 2615223-1   # 只跑部分切片
  $PY run_mask_pipeline.py --exclude 2615446-1,2615446-2,  # 排除配准失败的切片
  $PY run_mask_pipeline.py --skip-match                   # 只切图不匹配
  $PY run_mask_pipeline.py --also-judged                  # 额外输出按阈值判定的 geojson

  # 逐片流水线：每张切片先切图、立刻做 viewer-metrics 匹配，再进下一张。
  # 断点续跑：直接重跑即可（坐标由 mask 确定性生成，batch_cut 按
  # signature 跳过已完成 tile）；已匹配的切片会跳过，不重复过滤；
  # 要强制重切加 --force

输出（--out-root 默认 <data-root>/out）：
  <out-root>/patch_config.csv                 生成的坐标配置（一行一个 patch）
  <out-root>/tile_index.csv                   batch_cut 的执行索引
  <out-root>/image_patch_<HE stem>/he/        HE patch tif
  <out-root>/image_patch_<HE stem>/ihc/       IHC patch tif
  <out-root>/image_patch_<HE stem>/mask/      肿瘤二值 mask png
  <out-root>/image_patch_<HE stem>/he_geo/    HE geojson（viewer-metrics 最终版）
  <out-root>/image_patch_<HE stem>/ihc_geo/   IHC geojson（viewer-metrics 最终版）
  <out-root>/image_patch_<HE stem>/raw_geojson/{he_geo,ihc_geo}/
                                              batch_cut 生成的原始未筛选 geojson
  <out-root>/.batch_state/                    切图断点标记 + batch.log
  <out-root>/.pipeline/                       配对表 / 跳过原因 / 本脚本日志
注意：不再生成 viewer_geo/；两套 geojson 都保留（原始 + viewer-metrics）。
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import shutil
import subprocess
import sys
import time

import numpy as np
import tifffile
import zarr

TOOL_DIR = pathlib.Path(__file__).resolve().parent
BATCH_CUT = TOOL_DIR / "batch_cut_he_ihc.py"
DAB_MATCH = TOOL_DIR / "ihc_dab_match.py"

DEFAULT_DATA_ROOT = pathlib.Path(
    "/media/linjiatai/086399513677BED71/zhang/dataset/20260924_gd_he_ihc"
)

HE_EXTS = (".svs", ".tif", ".tiff")
MASK_EXTS = (".tif", ".tiff", ".png")
# 选 mask 金字塔层级时，要求一个核心在该层级上至少有这么多像素，
# 否则 5% 阈值的边界误差太大。
MIN_LEVEL_CELL_PX = 64
# HoVerNet dat 缺失时按约定直接跳过（用户确认）。
DEFAULT_EXPECT_MISSING_OK = True


# ---------------------------------------------------------------------------
# 日志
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


# ---------------------------------------------------------------------------
# 文件发现 / 配对
# ---------------------------------------------------------------------------
def stem_of(p: pathlib.Path) -> str:
    return p.name[: -len(p.suffix)]


def discover_he(he_dir: pathlib.Path) -> dict:
    """{HE stem: wsi path}"""
    out = {}
    for p in sorted(he_dir.iterdir()):
        if p.is_file() and p.suffix.lower() in HE_EXTS:
            out[stem_of(p)] = p
    return out


def discover_to(dirpath: pathlib.Path, exts) -> dict:
    """扫描 <xxx>_to_<HE>.<ext>，返回 {HE stem: {IHC stem: path}}。"""
    out = {}
    if not dirpath.is_dir():
        return out
    for p in sorted(dirpath.iterdir()):
        if not p.is_file() or p.suffix.lower() not in exts:
            continue
        base = p.name[: -len(p.suffix)]
        if "_to_" not in base:
            continue
        ihc_stem, he_stem = base.rsplit("_to_", 1)
        out.setdefault(he_stem, {})[ihc_stem] = p
    return out


def find_one(dirpath: pathlib.Path, stem: str, exts):
    for ext in exts:
        p = dirpath / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def resolve_ihc(he_stem, wsi_map, dat_map, log):
    """返回 (ihc_stem, ihc_wsi, ihc_dat)；配不上返回 (None, None, None)。"""
    wsis = wsi_map.get(he_stem, {})
    dats = dat_map.get(he_stem, {})
    for ihc_stem in sorted(wsis):
        if ihc_stem in dats:
            return ihc_stem, wsis[ihc_stem], dats[ihc_stem]
    if wsis and dats:
        ihc_stem = sorted(wsis)[0]
        dat_stem = sorted(dats)[0]
        log(f"[WARN] {he_stem}: IHC wsi/dat 命名不一致 "
            f"({ihc_stem} vs {dat_stem})，按各自第一个配对")
        return ihc_stem, wsis[ihc_stem], dats[dat_stem]
    return None, None, None


def he_mpp_size(path: pathlib.Path):
    """(mpp, width_px, height_px)，读不到 mpp 时退回 0.26264。"""
    import openslide

    s = openslide.open_slide(str(path))
    try:
        w, h = s.dimensions
        try:
            mpp = float(s.properties.get("openslide.mpp-x") or 0)
        except (TypeError, ValueError):
            mpp = 0.0
    finally:
        s.close()
    if mpp <= 0:
        mpp = 0.26264
    return mpp, w, h


# ---------------------------------------------------------------------------
# mask 网格选点
# ---------------------------------------------------------------------------
def _level_array(level):
    z = zarr.open(level.aszarr(), mode="r")
    if hasattr(z, "shape"):
        arr = np.asarray(z[:])
    else:
        keys = list(z.keys())
        key = "0" if "0" in keys else keys[0]
        arr = np.asarray(z[key][:])
    if arr.ndim == 3:
        arr = arr[..., 0]
    return arr


def mask_grid(mask_path: pathlib.Path, mpp, width_px, height_px,
              core_um, step_um, ratio_min, tumor_class, log):
    """不重叠网格上统计肿瘤占比，返回 (coords, stats)。

    coords: [(x_um, y_um), ...] 保留下来的核心中心（微米）
    stats : {n_cells, n_kept, n_tumor_px, level, down}
    """
    tf = tifffile.TiffFile(str(mask_path))
    try:
        series = tf.series[0]
        base_h = int(series.shape[0])
        core_l0 = core_um / mpp
        levels = list(series.levels) if getattr(series, "levels", None) else [series]
        # 取满足“核心 >= MIN_LEVEL_CELL_PX 像素”的最大金字塔层级（省内存），
        # 一个都满足就退回 level-0。
        pick = levels[0]
        for lv in levels:
            if core_l0 / (base_h / float(lv.shape[0])) >= MIN_LEVEL_CELL_PX:
                pick = lv
        down = base_h / float(pick.shape[0])
        arr = _level_array(pick)
        tumor = arr == tumor_class
        ph, pw = tumor.shape
        denom = (core_l0 / down) ** 2  # 满核心在该层级的像素数（越界按非肿瘤计）

        width_um, height_um = width_px * mpp, height_px * mpp
        nx = int(np.ceil(width_um / step_um))
        ny = int(np.ceil(height_um / step_um))
        coords = []
        n_tumor = 0
        for iy in range(ny):
            y0_um = iy * step_um
            cy_um = y0_um + core_um / 2.0
            if cy_um > height_um:
                continue
            ly0 = int(round(y0_um / mpp / down))
            ly1 = int(round((y0_um + core_um) / mpp / down))
            ly0c, ly1c = max(0, ly0), min(ph, ly1)
            for ix in range(nx):
                x0_um = ix * step_um
                cx_um = x0_um + core_um / 2.0
                if cx_um > width_um:
                    continue
                lx0 = int(round(x0_um / mpp / down))
                lx1 = int(round((x0_um + core_um) / mpp / down))
                lx0c, lx1c = max(0, lx0), min(pw, lx1)
                if lx1c <= lx0c or ly1c <= ly0c:
                    continue
                cnt = int(tumor[ly0c:ly1c, lx0c:lx1c].sum())
                n_tumor += cnt
                if cnt / denom >= ratio_min:
                    coords.append((cx_um, cy_um))
        stats = {"n_cells": nx * ny, "n_kept": len(coords),
                 "n_tumor_px": int(tumor.sum()), "down": down}
        return coords, stats
    finally:
        tf.close()


# ---------------------------------------------------------------------------
# 任务规划
# ---------------------------------------------------------------------------
def selected_stems(all_stems, only, exclude=None):
    stems = all_stems
    if only:
        tokens = [t.strip() for t in only.split(",") if t.strip()]
        stems = [s for s in stems if any(t in s for t in tokens)]
        if not stems:
            raise SystemExit("--only 没有匹配到任何切片")
    if exclude:
        # 支持子串，与 --only 一致；例如 --exclude 2615446-1,2615446-2
        tokens = [t.strip() for t in exclude.split(",") if t.strip()]
        stems = [s for s in stems if not any(t in s for t in tokens)]
    return stems


def build_plan(args, log):
    """配对 + 文件完整性检查。返回 (plan, skipped)。"""
    he_dir = pathlib.Path(args.he_dir)
    ihc_dir = pathlib.Path(args.ihc_dir)
    mask_dir = pathlib.Path(args.mask_dir)
    he_dat_dir = pathlib.Path(args.he_dat_dir)
    ihc_dat_dir = pathlib.Path(args.ihc_dat_dir)

    for d, name in ((he_dir, "HE"), (ihc_dir, "IHC"), (mask_dir, "mask"),
                    (he_dat_dir, "HE dat"), (ihc_dat_dir, "IHC dat")):
        if not d.is_dir():
            raise SystemExit(f"{name} 目录不存在：{d}")

    he_files = discover_he(he_dir)
    if not he_files:
        raise SystemExit(f"{he_dir} 里没有 HE 图像")
    wsi_map = discover_to(ihc_dir, (".tiff", ".tif"))
    dat_map = discover_to(ihc_dat_dir, (".dat",))

    plan, skipped = [], []
    stems = selected_stems(sorted(he_files), args.only,
                           getattr(args, "exclude", None))
    for stem in stems:
        he_wsi = he_files[stem]
        mask = find_one(mask_dir, stem, MASK_EXTS)
        he_dat = find_one(he_dat_dir, stem, (".dat",))
        ihc_stem, ihc_wsi, ihc_dat = resolve_ihc(stem, wsi_map, dat_map, log)

        reasons = []
        if mask is None:
            reasons.append("缺肿瘤 mask")
        if he_dat is None:
            reasons.append("缺 HoVerNet dat")
        if ihc_wsi is None:
            reasons.append("缺配准 IHC")
        elif ihc_dat is None:
            reasons.append("缺 IHC cellpose dat")
        if reasons:
            skipped.append({"slide": stem, "reason": "；".join(reasons)})
            continue

        plan.append({
            "stem": stem,
            "he_wsi": he_wsi,
            "he_dat": he_dat,
            "ihc_stem": ihc_stem,
            "ihc_wsi": ihc_wsi,
            "ihc_dat": ihc_dat,
            "mask": mask,
        })
    return plan, skipped


def grid_all(args, plan, log):
    """给 plan 里每张切片算 patch 中心，结果放进 rec['coords']。"""
    core_um = float(args.tile_size) * float(args.out_mpp)
    step_um = float(args.step_um) if args.step_um else core_um
    for rec in plan:
        mpp, w, h = he_mpp_size(rec["he_wsi"])
        coords, stats = mask_grid(
            rec["mask"], mpp, w, h, core_um, step_um,
            float(args.tumor_ratio), int(args.tumor_class), log,
        )
        if args.max_per_slide and len(coords) > args.max_per_slide:
            coords = coords[: args.max_per_slide]
        rec["coords"] = coords
        rec["mpp"] = mpp
        rec["grid_stats"] = stats
        log(f"  {rec['stem']}: 网格 {stats['n_cells']}，"
            f"保留 {len(coords)}/{stats['n_kept']}（肿瘤占比>={args.tumor_ratio:.0%}，"
            f"mask 金字塔 x{stats['down']:g}），mpp={mpp:g}")


# ---------------------------------------------------------------------------
# CSV / 子进程
# ---------------------------------------------------------------------------
def final_dir_name(stem: str) -> str:
    """最终交付目录名：image_patch_<切片名>。"""
    return f"image_patch_{stem}"


def migrate_final_dirs(out_root: pathlib.Path, plan, log):
    """旧版输出在 <out>/<stem>，改名为 <out>/image_patch_<stem> 以复用 tile。"""
    for rec in plan:
        old = out_root / rec["stem"]
        new = out_root / final_dir_name(rec["stem"])
        if old.is_dir() and not new.exists():
            old.rename(new)
            log(f"  目录改名：{old.name} -> {new.name}")
        if new.is_dir():
            stale = new / "viewer_geo"
            if stale.is_dir():
                shutil.rmtree(stale)
                log(f"  删除旧中间目录：{stale}")


def write_config_csv(path: pathlib.Path, plan, out_root=None):
    # 逐片模式下 CSV 放在 .pipeline/，但 out_dir 必须指向真正的输出根。
    out_root = pathlib.Path(out_root) if out_root is not None else path.parent
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["slide", "x_um", "y_um", "he_wsi", "he_dat",
              "ihc_wsi", "ihc_dat", "ihc_stem", "mask_wsi", "out_dir"]
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for rec in plan:
            for x_um, y_um in rec["coords"]:
                w.writerow({
                    "slide": rec["stem"],
                    "x_um": f"{x_um:.3f}",
                    "y_um": f"{y_um:.3f}",
                    "he_wsi": str(rec["he_wsi"]),
                    "he_dat": str(rec["he_dat"]),
                    "ihc_wsi": str(rec["ihc_wsi"]),
                    "ihc_dat": str(rec["ihc_dat"]),
                    "ihc_stem": rec["ihc_stem"],
                    "mask_wsi": str(rec["mask"]),
                    "out_dir": str(out_root / final_dir_name(rec["stem"])),
                })
    tmp.replace(path)
    return path


def write_skipped_csv(path: pathlib.Path, skipped):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["slide", "reason"])
        w.writeheader()
        for row in skipped:
            w.writerow(row)


def run_cut(args, csv_path, log, label=None):
    cmd = [
        sys.executable, str(BATCH_CUT),
        "--config", str(csv_path),
        "--data-root", str(args.data_root),
        "--out-root", str(args.out_root),
        "--layout", "image",
        "--tile-size", str(args.tile_size),
        "--margin", str(args.margin),
        "--overflow", str(args.overflow),
        "--out-mpp", str(args.out_mpp),
        "--simplify", str(args.simplify),
        "--no-preview",
        "--skip-validation",
    ]
    if args.force:
        cmd.append("--force")
    if args.stop_on_error:
        cmd.append("--stop-on-error")
    log("")
    log(f"=== 切图{f'：{label}' if label else ''}（batch_cut_he_ihc.py） ===")
    log("命令：" + " ".join(cmd))
    t0 = time.time()
    rc = subprocess.run(cmd).returncode
    log(f"切图结束，returncode={rc}，用时 {(time.time() - t0) / 60:.1f} min")
    return rc


def backup_raw_geojson(out_dir: pathlib.Path, log):
    """把 batch_cut 生成的原始 geojson 备份到 raw_geojson/。

    he_geo/、ihc_geo/ 随后会被 viewer-metrics 就地覆盖，所以先留一份。
    已经是 v4 viewer 版的文件不备份，避免把过滤后的结果当成原始版。
    """
    for sub in ("he_geo", "ihc_geo"):
        src_dir = out_dir / sub
        if not src_dir.is_dir():
            continue
        dst_dir = out_dir / "raw_geojson" / sub
        dst_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        for f in sorted(src_dir.glob("*.geojson")):
            dst = dst_dir / f.name
            if dst.exists():
                continue
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            feats = data.get("features") or []
            props = (feats[0].get("properties") or {}) if feats else {}
            if "pathoalign_dab" in props or "pathoalign_matched_he" in props:
                continue  # 已经是 viewer-metrics 版，不覆盖原始备份
            shutil.copy2(f, dst)
            copied += 1
        if copied:
            log(f"  原始 geojson 备份：{dst_dir.relative_to(out_dir)}（{copied} 个）")


def run_match_one(args, rec, log):
    """单张切片：备份原始 geojson + 跑 viewer-metrics，失败返回 1。"""
    extra = [
        "--max-dist", str(args.max_dist),
        "--min-score", str(args.min_score),
        "--w-dist", str(args.w_dist),
        "--w-overlap", str(args.w_overlap),
        "--min-overlap", str(args.min_overlap),
    ]
    out_dir = pathlib.Path(args.out_root) / final_dir_name(rec["stem"])
    ihc_geo = out_dir / "ihc_geo"
    if not ihc_geo.is_dir() or not list(ihc_geo.glob("*.geojson")):
        log(f"[跳过] {rec['stem']}: 没有 IHC geojson（该切片切图未完成？）")
        return 0
    backup_raw_geojson(out_dir, log)
    cmd = [sys.executable, str(DAB_MATCH),
           "--root", str(out_dir), "--viewer-metrics",
           "--output-dir", str(out_dir)] + extra
    log(f"\n--- 匹配 {rec['stem']} ---")
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        log(f"[ERROR] {rec['stem']}: ihc_dab_match returncode={rc}")
        return 1
    if args.also_judged:
        cmd2 = [sys.executable, str(DAB_MATCH),
                "--root", str(out_dir),
                "--dab-threshold", str(args.dab_threshold)] + extra
        if subprocess.run(cmd2).returncode != 0:
            log(f"[ERROR] {rec['stem']}: judged 模式失败")
            return 1
    return 0


def run_match(args, plan, log):
    """兼容旧调用：逐张匹配全部切片（主流程已改为逐片即时匹配）。"""
    fails = sum(run_match_one(args, rec, log) for rec in plan)
    log(f"\n匹配完成：{len(plan)} 个切片，失败 {fails}")
    return fails


def merge_tile_index(out_root: pathlib.Path, stems, log):
    """逐片调用 batch_cut 会各自覆盖 tile_index.csv，这里合并成一份总索引。"""
    parts = [out_root / ".pipeline" / f"tile_index_{s}.csv" for s in stems]
    parts = [p for p in parts if p.is_file()]
    if not parts:
        return
    merged = {}
    fields = None
    for p in parts:
        with open(p, encoding="utf-8-sig", newline="") as f:
            r = csv.DictReader(f)
            fields = r.fieldnames or fields
            for row in r:
                # batch_cut 的 tile_index 是累积写入的，后一片的备份会包含
                # 前一片的行，这里按 (slide, stem) 去重。
                key = (row.get("slide", ""),
                       row.get("stem") or f"index:{row.get('index', '')}")
                merged[key] = row
    rows = list(merged.values())
    if not fields:
        return
    dst = out_root / "tile_index.csv"
    with open(dst, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    log(f"索引合并：{dst}（{len(rows)} 行）")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def print_check(plan, skipped, log):
    log(f"配对通过 {len(plan)} 张，跳过 {len(skipped)} 张")
    for rec in plan:
        log(f"  [OK]   {rec['stem']:<16} -> {rec['ihc_stem']:<16} "
            f"mask={rec['mask'].name}  he_dat={rec['he_dat'].name}")
    for row in skipped:
        log(f"  [SKIP] {row['slide']:<16} {row['reason']}")


def main():
    p = argparse.ArgumentParser(
        description="mask 自动选点 -> batch_cut 切图 -> ihc_dab_match 匹配分级"
    )
    p.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT),
                   help="数据根目录（默认 20260924_gd_he_ihc）")
    p.add_argument("--he-dir", default=None, help="默认 <data-root>/1.he")
    p.add_argument("--ihc-dir", default=None, help="默认 <data-root>/2.reg_ihc")
    p.add_argument("--ihc-dat-dir", default=None,
                   help="默认 <data-root>/3.cellpose_ihc")
    p.add_argument("--mask-dir", default=None,
                   help="默认 <data-root>/4.he_mask/tc_mask_tif")
    p.add_argument("--he-dat-dir", default=None,
                   help="默认 <data-root>/5.he_tumur_seg/dat")
    p.add_argument("--out-root", default=None, help="默认 <data-root>/out")
    p.add_argument("--only", default=None,
                   help="只跑这些切片，逗号分隔，支持子串")
    p.add_argument("--exclude", default=None,
                   help="排除这些切片，逗号分隔，支持子串；"
                        "例：--exclude 2615446-1,2615446-2")
    p.add_argument("--check", action="store_true",
                   help="只检查配对和文件完整性")
    p.add_argument("--dry-run", action="store_true",
                   help="检查 + mask 网格统计 + 写坐标 CSV，不切图不匹配")
    p.add_argument("--force", action="store_true", help="强制重跑已切过的 tile")
    p.add_argument("--skip-cut", action="store_true", help="只算坐标，不切图")
    p.add_argument("--skip-match", action="store_true", help="只切图，不匹配分级")
    p.add_argument("--stop-on-error", action="store_true",
                   help="传给 batch_cut：第一个 tile 失败就停止")
    # 切图几何（必须与 mask 网格一致，改了会导致选点和切图对不上）
    p.add_argument("--tile-size", type=int, default=1000,
                   help="核心边长（输出像素），默认 1000")
    p.add_argument("--margin", type=int, default=0, help="四周冗余（输出像素），默认 0")
    p.add_argument("--overflow", type=int, default=0, help="geojson 画布外冗余，默认 0")
    p.add_argument("--out-mpp", type=float, default=0.5, help="输出 mpp，默认 0.5")
    p.add_argument("--simplify", type=float, default=0.5, help="轮廓简化容差")
    # mask 选点
    p.add_argument("--tumor-ratio", type=float, default=0.40,
                   help="核心内肿瘤像素占比阈值，默认 0.40（40%%）")
    p.add_argument("--tumor-class", type=int, default=1,
                   help="mask 里的肿瘤类别值，默认 1")
    p.add_argument("--step-um", type=float, default=None,
                   help="网格步长（微米），默认 = 核心边长（不重叠）")
    p.add_argument("--max-per-slide", type=int, default=None,
                   help="每张切片最多取前 N 个 patch（试点验证用）")
    # 匹配参数（透传给 ihc_dab_match）
    p.add_argument("--max-dist", type=float, default=20.0,
                   help="HE/IHC 质心距离上限 px（默认 20）")
    p.add_argument("--min-score", type=float, default=0.25,
                   help="匹配分数门槛（默认 0.25）")
    p.add_argument("--w-dist", type=float, default=0.5)
    p.add_argument("--w-overlap", type=float, default=0.5)
    p.add_argument("--min-overlap", type=float, default=0.0)
    p.add_argument("--also-judged", action="store_true",
                   help="除 viewer-metrics 外，再按阈值输出判定着色的 geojson")
    p.add_argument("--dab-threshold", type=float, default=0.015,
                   help="also-judged 模式的 DAB 阈值，默认 0.015")
    args = p.parse_args()

    root = pathlib.Path(args.data_root)
    args.he_dir = args.he_dir or str(root / "1.he")
    args.ihc_dir = args.ihc_dir or str(root / "2.reg_ihc")
    args.ihc_dat_dir = args.ihc_dat_dir or str(root / "3.cellpose_ihc")
    args.mask_dir = args.mask_dir or str(root / "4.he_mask/tc_mask_tif")
    args.he_dat_dir = args.he_dat_dir or str(root / "5.he_tumur_seg/dat")
    args.out_root = str(root / "out") if args.out_root is None else args.out_root

    out_root = pathlib.Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    log = Logger(out_root / ".pipeline" / "pipeline.log")
    rc = 0
    try:
        log("=" * 78)
        log(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  run_mask_pipeline 启动")
        log(f"python = {sys.executable}")
        log(f"data_root = {root}")
        log(f"out_root  = {out_root}")
        log(f"tile_size={args.tile_size} margin={args.margin} "
            f"out_mpp={args.out_mpp} tumor_ratio={args.tumor_ratio} "
            f"tumor_class={args.tumor_class} step_um={args.step_um or '核心边长'}")

        # ---------- 第 1 步：配对 + 完整性 ----------
        log("")
        log("=== 第 1 步：文件配对与完整性检查 ===")
        plan, skipped = build_plan(args, log)
        print_check(plan, skipped, log)
        migrate_final_dirs(out_root, plan, log)
        write_skipped_csv(out_root / ".pipeline" / "skipped.csv", skipped)
        if not plan:
            log("[ERROR] 没有任何可处理的切片")
            return 2
        if args.check:
            return 0

        # ---------- 第 1.5 步：mask 网格选点 ----------
        log("")
        log("=== 第 1.5 步：mask 网格选点 ===")
        grid_all(args, plan, log)
        total = sum(len(r["coords"]) for r in plan)
        zero = [r["stem"] for r in plan if not r["coords"]]
        log(f"共 {len(plan)} 张切片、{total} 个 patch；"
            f"0 patch 的切片 {len(zero)} 张"
            + (f"：{', '.join(zero)}" if zero else ""))
        csv_path = write_config_csv(out_root / "patch_config.csv", plan)
        log(f"坐标配置：{csv_path}")
        if args.dry_run or args.skip_cut:
            log("[dry-run] 到此结束，未切图、未匹配。")
            return 0

        # ---------- 第 2/3 步：逐片 切图 -> 立即匹配 ----------
        # 每张切片单独生成 CSV 并调用 batch_cut，切完立刻 ihc_dab_match。
        # 这样中断时已完成切片已有完整结果，未完成的下次重跑会续传。
        done_slides = []
        for i, rec in enumerate(plan, 1):
            stem = rec["stem"]
            log("")
            log(f"=== [{i}/{len(plan)}] {stem}：切图 + 匹配 ===")
            slide_csv = out_root / ".pipeline" / f"patch_config_{stem}.csv"
            write_config_csv(slide_csv, [rec], out_root)
            cut_rc = run_cut(args, slide_csv, log, label=stem)
            # batch_cut 每次都会覆盖 out_root/tile_index.csv，这里留一份该片的
            idx_src = out_root / "tile_index.csv"
            if idx_src.is_file():
                shutil.copy2(idx_src,
                             out_root / ".pipeline" / f"tile_index_{stem}.csv")
            done_slides.append(stem)
            if cut_rc != 0:
                rc = 1
                log(f"[WARN] {stem} batch_cut 返回 {cut_rc}")
            if args.skip_match:
                log(f"[--skip-match] {stem} 跳过匹配。")
                continue
            if run_match_one(args, rec, log):
                rc = 1

        merge_tile_index(out_root, done_slides, log)

        log("")
        log("=" * 78)
        log(f"全部结束：切片 {len(plan)}（跳过 {len(skipped)}），"
            f"patch {total}，returncode={rc}")
        log(f"最终产物：{out_root}/image_patch_<HE stem>/"
            f"{{he,ihc,mask,he_geo,ihc_geo}}/（viewer-metrics 最终版）"
            f" + raw_geojson/{{he_geo,ihc_geo}}/（原始版），无 viewer_geo 中间目录")
        log(f"索引：{out_root}/tile_index.csv")
        return rc
    finally:
        log.close()


if __name__ == "__main__":
    sys.exit(main())
