#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""最简手动版：输入 HE/IHC 路径 + 粘贴坐标，直接切 patch。

不需要编辑脚本，也不需要 CSV。两种用法：

1) 交互式（推荐，直接运行，按提示输入）：

    .venv/bin/python cut_patches.py

2) 一行命令（路径和坐标都给）：

    .venv/bin/python cut_patches.py \
      --he-wsi  /path/he.svs \
      --he-dat  /path/he.dat \
      --ihc-wsi /path/ihc_warped.tiff \
      --ihc-dat /path/ihc_warped.dat \
      --out     /path/out/2615446-1 \
      --coords "13000,5000;13500,8000;19000,8000"

坐标支持直接粘贴原格式，一行一个：

    1.13000,5000
    2.13500,8000
    3.19000,8000

也支持：

    13000,5000
    13000 5000
    x=13000 y=5000

坐标默认单位微米；如果是 level-0 像素，加 --center-unit px。

输出默认分到五个子目录（不存在会自动创建）：

    <out>/he/       HE tile .tif
    <out>/ihc/      IHC tile .tif
    <out>/he_geo/   HE GeoJSON
    <out>/ihc_geo/  IHC GeoJSON
    <out>/mask/     肿瘤 mask .png（二值 0/255）

mask 默认从 <数据根>/mask/<HE名>.tif 自动找；交互式运行时会单独问一句，
直接回车表示跳过 mask。也可以用 --mask-wsi 指定。
要旧的全部放一个目录，加 --layout flat。

切割完成后会自动执行 HE 肿瘤细胞筛选 + IHC DAB 阳性判定（参数沿用
ihc_dab_match.py 的默认值），因此 he_geo/ 和 ihc_geo/ 里最终留下的是
判定后的 GeoJSON；覆盖前的原始配准 GeoJSON 备份到：

    <out>/raw_geojson/he_geo/    原始 HE GeoJSON
    <out>/raw_geojson/ihc_geo/   原始 IHC GeoJSON

其它输出（HE/IHC tif、mask、预览、meta）保持不变。只有 image 布局
且输出了 IHC tile（且不是 --ihc-points）时才会执行判定；否则跳过。

只检查不切图：
    .venv/bin/python cut_patches.py ... --check

只预览会切哪些 patch：
    .venv/bin/python cut_patches.py ... --dry-run
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

import openslide

HERE = pathlib.Path(__file__).resolve().parent
BATCH = HERE / "batch_cut_he_ihc.py"
JUDGE = HERE / "ihc_dab_match.py"
RAW_GEO_DIR = "raw_geojson"
JUDGE_MARK = ".judge_state.json"
DEFAULT_QPATH = "/home/linjiatai/QuPath/QuPath/bin/QuPath"


# ---------------------------------------------------------------------------
# 坐标解析
# ---------------------------------------------------------------------------
def parse_coords(text):
    """解析坐标文本，返回 [(x, y), ...]。"""
    coords = []
    # 分号也可以分隔坐标，方便 --coords "13000,5000;13500,8000"
    text = str(text).replace("；", "\n").replace(";", "\n")
    for lineno, raw in enumerate(text.splitlines(), 1):
        s = raw.strip().strip('"').strip("'")
        if not s or s.startswith("#"):
            continue
        s = s.split("#", 1)[0].strip()
        if not s:
            continue
        s = s.replace("，", ",").replace("：", ":")

        # 去掉 "1." / "1、" / "1)" 这种序号前缀。
        # 只匹配 1-3 位序号，避免把 13000.5,5000 的小数点当序号。
        m = re.match(r"^(\d{1,3})\s*[.、)]\s*(.+)$", s)
        if m and re.search(r"[,;\s]", m.group(2)):
            s = m.group(2).strip()

        s = s.strip("()[]{} ")
        # 支持 x=13000 y=5000 / x:13000 y:5000
        s = re.sub(r"[xX]\s*[:=]\s*", "", s)
        s = re.sub(r"[yY]\s*[:=]\s*", "", s)

        parts = [p for p in re.split(r"[,;\s]+", s) if p]
        # 支持 "1 13000 5000"（序号 + 空格分隔坐标）
        if (len(parts) >= 3 and parts[0].isdigit()
                and len(parts[0]) <= 3):
            try:
                float(parts[1])
                float(parts[2])
                parts = parts[1:]
            except ValueError:
                pass
        if len(parts) < 2:
            raise ValueError(
                f"第 {lineno} 行坐标格式不对：{raw!r}\n"
                f"  支持：13000,5000 / 1.13000,5000 / 13000 5000"
            )
        try:
            x, y = float(parts[0]), float(parts[1])
        except ValueError:
            raise ValueError(f"第 {lineno} 行坐标不是数字：{raw!r}")
        coords.append((x, y))
    if not coords:
        raise ValueError("没有解析到任何坐标")
    return coords


def read_text_file(path):
    p = pathlib.Path(path)
    if not p.is_file():
        raise SystemExit(f"坐标文件不存在：{p}")
    return p.read_text(encoding="utf-8-sig")


def format_coords(coords, unit="um"):
    lines = []
    n = len(coords)
    show = range(n) if n <= 8 else list(range(5)) + [None] + list(range(n - 2, n))
    for i in show:
        if i is None:
            lines.append("  ...")
            continue
        x, y = coords[i]
        lines.append(f"  {i + 1:02d}. {x:g}, {y:g} {unit}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 路径 / 交互
# ---------------------------------------------------------------------------
def clean_path(value):
    v = str(value).strip().strip('"').strip("'")
    # 终端拖文件时，空格有时会被转义成 "\ "
    return v.replace("\\ ", " ")


def prompt_path(label, default=None, must_exist=True):
    hint = f" [{default}]" if default else ""
    while True:
        v = clean_path(input(f"{label}{hint}: "))
        if not v and default:
            v = str(default)
        if not v:
            print("  不能为空，请重新输入。")
            continue
        p = pathlib.Path(v).expanduser()
        if must_exist and not p.is_file():
            print(f"  文件不存在：{p}")
            continue
        return str(p.resolve() if p.exists() else p)


def prompt_optional_path(label, default=None):
    """可选路径：回车（或无默认值时空回车）返回 None。"""
    hint = f" [{default}]\n  回车跳过" if default else " [回车跳过]"
    while True:
        v = clean_path(input(f"{label}{hint}: "))
        if not v:
            return str(default).strip() if default else None
        p = pathlib.Path(v).expanduser()
        if p.is_file():
            return str(p.resolve())
        print("  文件不存在，请重新输入（或直接回车跳过）。")


def prompt_coords():
    print("\n粘贴坐标，一行一个（支持 13000,5000 / 1.13000,5000）。")
    print("也可以直接拖一个坐标 .txt 文件进来。")
    print("粘贴完，最后按一次回车（出现空行）结束：")
    lines = []
    while True:
        try:
            line = input()
        except EOFError:
            break
        if not line.strip():
            break
        lines.append(line)
    text = "\n".join(lines)
    # 如果拖进来的是一个文本文件，直接读文件内容。
    if "\n" not in text:
        p = pathlib.Path(clean_path(text)).expanduser()
        if p.is_file():
            text = p.read_text(encoding="utf-8-sig")
    return text


def ask_yes(prompt, default=True):
    v = input(prompt).strip().lower()
    if not v:
        return default
    return v in ("y", "yes", "是", "1", "true")


IHC_LETTER = {"1": "C", "2": "E", "3": "K", "4": "P"}
IHC_DIRS = ("ihc", "ihc_reg", "reg_ihc", "ihc_registered", "registered")


def guess_ihc_wsi(he_wsi):
    """在常见目录里找与 HE 配对的 IHC 图。

    支持：
      2615446-1 -> ihc/2615446-C_warped.tiff
      2615223-2 -> ihc/2615223-P_to_2615223-2.tiff
      2615223-2 -> ihc_reg/2615223-E.tiff
    """
    p = pathlib.Path(he_wsi)
    m = re.search(r"-(\d)$", p.stem)
    if not m:
        return None
    letter = IHC_LETTER.get(m.group(1))
    prefix = p.stem[:m.start()]
    root = p.parent.parent

    exact = []
    if letter:
        exact += [f"{prefix}{letter}_warped.tiff",
                  f"{prefix}-{letter}_warped.tiff",
                  f"{prefix}{letter}.tiff",
                  f"{prefix}-{letter}.tiff"]
    patterns = [f"*_to_{p.stem}.tiff", f"*_to_{p.stem}_warped.tiff"]

    for d in IHC_DIRS:
        base = root / d
        if not base.is_dir():
            continue
        for name in exact:
            q = base / name
            if q.is_file():
                return str(q)
        for pat in patterns:
            hits = sorted(base.glob(pat))
            if hits:
                return str(hits[0])
    return None


def guess_mask_wsi(he_wsi):
    """推断与 HE 对齐的肿瘤 mask：优先 <root>/mask/<HE名>.tif。"""
    p = pathlib.Path(he_wsi)
    root = p.parent.parent
    candidates = [
        root / "mask" / f"{p.stem}.tif",
        p.parent.parent.parent / "mask" / f"{p.stem}.tif",
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand)
    return None


def guess_he_dat(he_wsi):
    p = pathlib.Path(he_wsi)
    cand = p.parent.parent / "he_dat" / f"{p.stem}.dat"
    return str(cand) if cand.is_file() else None


def guess_ihc_dat(ihc_wsi):
    p = pathlib.Path(ihc_wsi)
    name = p.name
    if name.endswith("_warped.tiff"):
        stem = name[:-len("_warped.tiff")]
    else:
        stem = p.stem
    base = p.parent.parent / "ihc_dat"
    for cand in (f"{stem}_warped.dat", f"{stem}.dat"):
        q = base / cand
        if q.is_file():
            return str(q)
    return None


def default_out_dir(he_wsi):
    p = pathlib.Path(he_wsi)
    if p.parent.name.lower() in ("he", "wsi", "he_wsi"):
        return p.parent.parent / "out" / p.stem
    return p.parent / "out" / p.stem


def read_mpp(he_wsi):
    slide = openslide.OpenSlide(str(he_wsi))
    try:
        for key in ("openslide.mpp-x", "openslide.mpp-y"):
            try:
                mpp = float(slide.properties.get(key))
                if mpp > 0:
                    return mpp
            except Exception:
                pass
    finally:
        slide.close()
    return 0.26264


# ---------------------------------------------------------------------------
# 切割后判定：HE 肿瘤细胞筛选 + IHC DAB 阳性
# ---------------------------------------------------------------------------
def _geo_stat(path):
    try:
        st = path.stat()
        return [st.st_size, st.st_mtime_ns]
    except OSError:
        return None


def _geo_pairs(out_dir):
    """按 ihc_dab_match.py 的命名规则配对 (IHC geojson, HE geojson)。"""
    he_geo_dir = pathlib.Path(out_dir) / "he_geo"
    ihc_geo_dir = pathlib.Path(out_dir) / "ihc_geo"
    pairs = []
    if ihc_geo_dir.is_dir():
        for f in sorted(ihc_geo_dir.glob("*.geojson")):
            stem = f.name[:-len(".geojson")]
            if "_IHC_" not in stem:
                continue
            base = stem.rsplit("_IHC_", 1)[0]
            pairs.append((f, he_geo_dir / f"{base}_HE.geojson"))
    return pairs


def judge_outputs(out_dir):
    """覆盖 he_geo/、ihc_geo/ 中的 GeoJSON 为判定后版本，原始版先备份。

    用 .judge_state.json 记录判定后各 IHC GeoJSON 的大小/mtime：
    - 文件状态一致 => 已是判定版，续跑时不重复备份；
    - 文件状态变了 => 切割过程重新生成了原始 GeoJSON，先备份再判定。
    """
    out_dir = pathlib.Path(out_dir)
    mark_path = out_dir / JUDGE_MARK
    pairs = _geo_pairs(out_dir)
    if not pairs:
        print("[WARN] 未找到 IHC GeoJSON，跳过 DAB 判定")
        return 0

    try:
        mark = json.loads(mark_path.read_text(encoding="utf-8"))
        if not isinstance(mark, dict):
            mark = {}
    except Exception:
        mark = {}

    fresh = [(ihc, he) for ihc, he in pairs
             if mark.get(ihc.name) != _geo_stat(ihc)]
    if not fresh:
        print("[跳过] GeoJSON 已是判定后版本，原始备份在 "
              f"{out_dir / RAW_GEO_DIR}")
        return 0

    for ihc_gj, he_gj in fresh:
        for src, sub in ((ihc_gj, "ihc_geo"), (he_gj, "he_geo")):
            if not src.is_file():
                continue
            dst = out_dir / RAW_GEO_DIR / sub / src.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    print(f"\n判定：原始配准 GeoJSON 备份到 {out_dir / RAW_GEO_DIR}")

    cmd = [
        sys.executable, str(JUDGE),
        "--root", str(out_dir),
        "--he-dir", str(out_dir / "he"),
        "--ihc-dir", str(out_dir / "ihc"),
        "--he-geo-dir", str(out_dir / "he_geo"),
        "--ihc-geo-dir", str(out_dir / "ihc_geo"),
        "--output-dir", str(out_dir),
        # 参数与 ihc_dab_match.py 默认值一致，显式写死避免默认值变动。
        "--match-mode", "he-first",
        "--dab-threshold", "0.02",
        "--max-dist", "20",
        "--w-dist", "0.5",
        "--w-overlap", "0.5",
        "--min-overlap", "0",
        "--min-score", "0.25",
        "--cluster-pos-mode", "max",
        "--ihc-pos-name", "IHC: Positive",
        "--he-pos-name", "HE: Positive",
    ]
    print("执行 HE 肿瘤细胞筛选 + IHC DAB 阳性判定 ...")
    sys.stdout.flush()
    rc = subprocess.run(cmd).returncode
    if rc != 0:
        print(f"[ERROR] 判定失败，返回码 {rc}；原始 GeoJSON 已备份，可直接重跑")
        return rc

    for ihc_gj, _ in pairs:
        st = _geo_stat(ihc_gj)
        if st is not None:
            mark[ihc_gj.name] = st
    tmp = mark_path.parent / (mark_path.name + ".tmp")
    tmp.write_text(json.dumps(mark, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, mark_path)
    print(f"判定完成：he_geo/、ihc_geo/ 已是判定后版本；"
          f"原始备份在 {out_dir / RAW_GEO_DIR}")
    return 0


# ---------------------------------------------------------------------------
# 调用 batch_cut_he_ihc.py
# ---------------------------------------------------------------------------
def run_one(args, he_wsi, he_dat, ihc_wsi, ihc_dat, out_dir,
            coords_text, mask_wsi=None, interactive=False):
    he_wsi = str(pathlib.Path(he_wsi).expanduser().resolve())
    he_dat = str(pathlib.Path(he_dat).expanduser().resolve())
    ihc_wsi = str(pathlib.Path(ihc_wsi).expanduser().resolve())
    ihc_dat = str(pathlib.Path(ihc_dat).expanduser().resolve())
    out_dir = pathlib.Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if mask_wsi:
        mask_wsi = str(pathlib.Path(mask_wsi).expanduser().resolve())

    for label, p in (("HE WSI", he_wsi), ("HE dat", he_dat),
                     ("IHC WSI", ihc_wsi), ("IHC dat", ihc_dat),
                     ("肿瘤 mask", mask_wsi)):
        if p and not pathlib.Path(p).is_file():
            print(f"[ERROR] {label} 不存在：{p}")
            return 2

    try:
        coords = parse_coords(coords_text)
    except ValueError as ex:
        print(f"[ERROR] {ex}")
        return 2

    unit = args.center_unit
    if unit == "px":
        mpp = read_mpp(he_wsi)
        coords = [(x * mpp, y * mpp) for x, y in coords]
        print(f"\n坐标按像素输入，已换算成微米（HE mpp={mpp:g}）")

    slide = (args.slide_name or pathlib.Path(he_wsi).stem).strip()
    print(f"\nHE   : {he_wsi}")
    print(f"HE dat: {he_dat}")
    print(f"IHC  : {ihc_wsi}")
    print(f"IHC dat: {ihc_dat}")
    print(f"肿瘤 mask: {mask_wsi or '无（本次不切 mask）'}")
    print(f"输出 : {out_dir}")
    print(f"切片 : {slide}")
    print(f"patch: {len(coords)} 个")
    print(format_coords(coords, "um"))

    if not args.check and not args.dry_run and not args.yes:
        if not ask_yes("\n开始切割？[Y/n]: ", default=True):
            print("已取消。")
            return 0

    fd, csv_path = tempfile.mkstemp(suffix=".csv", prefix="cut_patches_")
    os.close(fd)
    try:
        with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["slide", "index", "x_um", "y_um",
                               "he_wsi", "he_dat", "ihc_wsi", "ihc_dat",
                               "mask_wsi", "out_dir"]
            )
            writer.writeheader()
            for i, (x, y) in enumerate(coords, 1):
                writer.writerow({
                    "slide": slide,
                    "index": i,
                    "x_um": f"{x:.6f}",
                    "y_um": f"{y:.6f}",
                    "he_wsi": he_wsi,
                    "he_dat": he_dat,
                    "ihc_wsi": ihc_wsi,
                    "ihc_dat": ihc_dat,
                    "mask_wsi": mask_wsi or "",
                    "out_dir": str(out_dir),
                })

        cmd = [
            sys.executable, str(BATCH),
            "--config", csv_path,
            "--out-root", str(out_dir),
            "--layout", str(args.layout),
            "--tile-size", str(args.tile_size),
            "--margin", str(args.margin),
            "--overflow", str(args.overflow),
            "--out-mpp", str(args.out_mpp),
            "--simplify", str(args.simplify),
            "--qupath-bin", str(args.qupath_bin),
        ]
        if args.skip_validation:
            cmd.append("--skip-validation")
        if args.no_preview:
            cmd.append("--no-preview")
        if args.no_ihc_tile:
            cmd.append("--no-ihc-tile")
        if args.no_mask_tile:
            cmd.append("--no-mask-tile")
        if args.ihc_points:
            cmd.append("--ihc-points")
        if args.force:
            cmd.append("--force")
        if args.check:
            cmd.append("--check")
        if args.dry_run:
            cmd.append("--dry-run")

        print()
        sys.stdout.flush()
        rc = subprocess.run(cmd).returncode
        judged = False
        if rc == 0 and not args.check and not args.dry_run:
            if args.layout != "image":
                print("\n[跳过判定] 需要 image 布局（--layout image）")
            elif args.no_ihc_tile:
                print("\n[跳过判定] --no-ihc-tile：没有 IHC tile 图无法测 DAB")
            elif args.ihc_points:
                print("\n[跳过判定] --ihc-points：IHC 是点不是多边形，无法判定")
            else:
                rc = judge_outputs(out_dir)
                judged = rc == 0
        if rc == 0:
            if args.check:
                print("\n检查完成。")
            elif args.dry_run:
                print("\n预览完成。")
            else:
                print(f"\n完成。输出目录：{out_dir}")
                if judged:
                    print(f"he_geo/、ihc_geo/ 为判定后版本；"
                          f"原始配准 GeoJSON 备份在 {out_dir / RAW_GEO_DIR}")
                print(f"索引：{out_dir / 'tile_index.csv'}")
                print(f"日志：{out_dir / '.batch_state' / 'batch.log'}")
        else:
            print(f"\n[ERROR] 切割或判定失败，返回码 {rc}")
        return rc
    finally:
        try:
            os.remove(csv_path)
        except OSError:
            pass


def interactive_loop(args):
    print("=" * 70)
    print("HE/IHC patch 切割：按提示输入路径，然后粘贴坐标")
    print("路径可以直接把文件拖进终端；坐标支持 13000,5000 或 1.13000,5000")
    print("=" * 70)
    first = True
    while True:
        print()
        he_wsi = prompt_path(
            "HE WSI (.svs)",
            default=args.he_wsi if first else None,
        )
        he_dat = prompt_path(
            "HE dat (.dat)",
            default=args.he_dat or guess_he_dat(he_wsi),
        )
        ihc_wsi = prompt_path(
            "IHC WSI (_warped.tiff)",
            default=args.ihc_wsi or guess_ihc_wsi(he_wsi),
        )
        ihc_dat = prompt_path(
            "IHC dat (.dat)",
            default=args.ihc_dat or guess_ihc_dat(ihc_wsi),
        )
        default_out = args.out or str(default_out_dir(he_wsi))
        out_dir = prompt_path("输出目录", default=default_out, must_exist=False)
        mask_wsi = prompt_optional_path(
            "肿瘤 mask (.tif，回车跳过)",
            default=args.mask_wsi or guess_mask_wsi(he_wsi),
        )
        coords_text = prompt_coords()
        rc = run_one(
            args, he_wsi, he_dat, ihc_wsi, ihc_dat, out_dir,
            coords_text, mask_wsi=mask_wsi, interactive=True,
        )
        first = False
        if not ask_yes("\n继续处理下一张？[y/N]: ", default=False):
            break
    return 0


def main():
    p = argparse.ArgumentParser(
        description="手动输入 HE/IHC 路径和坐标，直接切 patch"
    )
    p.add_argument("--he-wsi", default=None, help="HE .svs 路径")
    p.add_argument("--he-dat", default=None, help="HE .dat 路径")
    p.add_argument("--ihc-wsi", default=None, help="IHC 配准图 .tiff 路径")
    p.add_argument("--ihc-dat", default=None, help="IHC .dat 路径")
    p.add_argument("--mask-wsi", default=None,
                   help="肿瘤 mask .tif 路径；不填则自动找 <数据根>/mask/<HE名>.tif")
    p.add_argument("--out", default=None, help="输出目录")
    p.add_argument("--layout", choices=["flat", "image"], default="image",
                   help="输出布局：image（默认）= 分到 he/ihc/he_geo/"
                        "ihc_geo 四个子目录；flat = 全放输出目录")
    p.add_argument("--slide-name", default=None,
                   help="输出文件名前缀；默认用 HE 文件名（不含扩展名）")
    p.add_argument("--coords", default=None,
                   help="坐标文本，分号或换行分隔，如 '13000,5000;13500,8000'")
    p.add_argument("--coords-file", default=None,
                   help="坐标文本文件，一行一个")
    p.add_argument("--center-unit", choices=["um", "px"], default="um",
                   help="坐标单位：um（默认）或 level-0 像素")
    p.add_argument("--tile-size", type=int, default=1000)
    p.add_argument("--margin", type=int, default=50)
    p.add_argument("--overflow", type=int, default=50)
    p.add_argument("--out-mpp", type=float, default=0.5)
    p.add_argument("--simplify", type=float, default=0.5)
    p.add_argument("--skip-validation", action="store_true")
    p.add_argument("--no-preview", action="store_true")
    p.add_argument("--no-ihc-tile", action="store_true")
    p.add_argument("--no-mask-tile", action="store_true")
    p.add_argument("--ihc-points", action="store_true")
    p.add_argument("--force", action="store_true")
    p.add_argument("--check", action="store_true", help="只检查路径和坐标")
    p.add_argument("--dry-run", action="store_true", help="只预览，不切图")
    p.add_argument("--yes", "-y", action="store_true", help="跳过确认")
    p.add_argument("--qupath-bin", default=DEFAULT_QPATH)
    a = p.parse_args()

    if not BATCH.is_file():
        raise SystemExit(f"找不到批量脚本：{BATCH}")
    if not JUDGE.is_file():
        raise SystemExit(f"找不到判定脚本：{JUDGE}")
    if a.tile_size <= 0 or a.margin < 0 or a.overflow < 0:
        p.error("--tile-size 必须 >0，--margin/--overflow 必须 >=0")
    if a.out_mpp <= 0:
        p.error("--out-mpp 必须 >0")

    coords_text = None
    if a.coords_file:
        coords_text = read_text_file(a.coords_file)
    elif a.coords:
        coords_text = a.coords

    # 完全没给 HE 路径、也没给坐标：进入连续交互模式。
    if not a.he_wsi and coords_text is None:
        return interactive_loop(a)

    # 先尽量从 HE 路径自动推断 dat / IHC / 输出目录。
    he_wsi = a.he_wsi
    if not he_wsi:
        he_wsi = prompt_path("HE WSI (.svs)")
    he_dat = a.he_dat or guess_he_dat(he_wsi)
    ihc_wsi = a.ihc_wsi or guess_ihc_wsi(he_wsi)
    ihc_dat = a.ihc_dat or (guess_ihc_dat(ihc_wsi) if ihc_wsi else None)

    # 推断不出来的才提示。
    if not he_dat:
        he_dat = prompt_path("HE dat (.dat)")
    if not ihc_wsi:
        ihc_wsi = prompt_path("IHC WSI (_warped.tiff)")
        ihc_dat = ihc_dat or guess_ihc_dat(ihc_wsi)
    if not ihc_dat:
        ihc_dat = prompt_path("IHC dat (.dat)")

    if coords_text is None:
        print("路径已就绪，下面粘贴坐标。")
        coords_text = prompt_coords()
    out_dir = a.out or str(default_out_dir(he_wsi))
    mask_wsi = a.mask_wsi or guess_mask_wsi(he_wsi)
    return run_one(a, he_wsi, he_dat, ihc_wsi, ihc_dat, out_dir,
                   coords_text, mask_wsi=mask_wsi)


if __name__ == "__main__":
    sys.exit(main())
