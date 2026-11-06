#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""QuPath 手动拖动配准：裁 HE tile + 导出 HE/IHC GeoJSON。

流程：
  1. 从 HE SVS 裁一个以 (--center-x, --center-y) 为中心的 tile；
     默认 tile 5000x5000，四周再留 --margin 像素，输出画布会更大，
     这样拖动 IHC 标注时四周仍有标注/组织，不会拖到空白。
  2. HE dat / IHC dat 的轮廓从 proc 坐标换算到 HE 基准层像素，
     再减去画布左上角，写成 tile 局部坐标的 GeoJSON。
  3. 生成 QuPath 可打开的 pyramid TIFF、预览 PNG、tile_meta.json。
  4. 可选：用 QuPath headless 校验 GeoJSON 能否被 QuPath 解析。

QuPath 里的用法见同目录 README_qupath_manual_register.md。
"""

import argparse
import json
import os
import pathlib
import subprocess
import tempfile
import time

import cv2
import joblib
import numpy as np
import tifffile
from shapely.geometry import Polygon

QPATH_BIN = "/home/linjiatai/QuPath/QuPath/bin/QuPath"


# ---------------------------------------------------------------------------
# dat / 坐标
# ---------------------------------------------------------------------------
def _dims(info):
    proc = np.asarray(info["proc_dimensions"]).ravel()
    proc_h, proc_w = int(proc[0]), int(proc[1])
    base = info.get("base_dimensions", [proc_h, proc_w])
    base = np.asarray(base).ravel()
    base_h, base_w = int(base[0]), int(base[1])
    return proc_h, proc_w, base_h, base_w


def _scale_to_he(info, he_base_w, he_base_h):
    """dat 的 proc 坐标 -> HE 基准层坐标的 (sx, sy)。

    dat 先按自身 base_dimensions 还原到自己的基准层，再按注册关系
    映射到 HE 基准层。IHC 配准图正常情况下 base 尺寸与 HE 相同，比例为 1。
    """
    proc_h, proc_w, base_h, base_w = _dims(info)
    sx = (base_w / float(proc_w)) * (he_base_w / float(base_w))
    sy = (base_h / float(proc_h)) * (he_base_h / float(base_h))
    return sx, sy


def _load_nuclei(path):
    info = joblib.load(path)
    nuc = info.get("Nuclei")
    if not isinstance(nuc, dict) or not nuc:
        raise ValueError(f"{path} 里没有 Nuclei")
    return info, nuc


def _has_spike(ring):
    """检测 180° 回折尖刺；QuPath 的 reduction 对这类多边形会报错。"""
    pts = ring[:-1] if len(ring) > 1 and ring[0] == ring[-1] else ring
    n = len(pts)
    if n < 3:
        return True
    for i in range(n):
        a = np.asarray(pts[i - 1], dtype=float)
        b = np.asarray(pts[i], dtype=float)
        c = np.asarray(pts[(i + 1) % n], dtype=float)
        v1, v2 = b - a, c - b
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 < 1e-9 or n2 < 1e-9:
            return True
        # 几乎共线且方向相反 = 尖刺
        if np.dot(v1, v2) < 0 and abs(np.cross(v1, v2)) < 0.01 * n1 * n2:
            return True
    return False


def _ring_variants(poly, precision):
    """从一个 Polygon 生成候选闭合环（含 round 后 buffer 修复）。"""
    if poly.is_empty or poly.area < 0.5:
        return None
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    if poly.geom_type != "Polygon" or poly.area < 0.5:
        return None
    for prec in (precision, precision + 1, 6):
        ring = [[round(float(x), prec), round(float(y), prec)]
                for x, y in poly.exterior.coords]
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        p = Polygon(ring)
        if p.is_valid and p.area >= 0.5 and not _has_spike(ring):
            return ring
        fixed = p.buffer(0)
        if fixed.is_empty:
            continue
        if fixed.geom_type == "MultiPolygon":
            fixed = max(fixed.geoms, key=lambda g: g.area)
        if fixed.geom_type == "Polygon" and fixed.area >= 0.5:
            ring = [[round(float(x), prec), round(float(y), prec)]
                    for x, y in fixed.exterior.coords]
            if ring[0] != ring[-1]:
                ring.append(ring[0])
            if Polygon(ring).is_valid and not _has_spike(ring):
                return ring
    return None


def _ring_from_polygon(poly, precision=3):
    """把 shapely Polygon 转成 QuPath 能接受的闭合环。

    cellpose 轮廓有时自交或带尖刺；坐标 round 也可能把有效多边形
    弄成自交。先尝试原图，失败后逐步 simplify，最后 convex hull 兜底。
    """
    ring = _ring_variants(poly, precision)
    if ring:
        return ring
    for tol in (1.0, 2.0):
        try:
            simp = poly.simplify(tol, preserve_topology=True)
        except Exception:
            continue
        ring = _ring_variants(simp, precision)
        if ring:
            return ring
    try:
        return _ring_variants(poly.convex_hull, precision)
    except Exception:
        return None


def _feature_from_entry(e, sx, sy, x0, y0, canvas_w, canvas_h, simplify,
                        cls_name, color, idx, point_mode=False, clip_pad=0):
    """把 dat 的一个核转成 GeoJSON Feature；不在画布附近则返回 None。

    x0/y0 是坐标原点（画布左上角）；clip_pad 是允许超出画布的冗余像素。
    """
    box = e.get("box")
    if box is None:
        return None
    box = np.asarray(box, dtype=float).reshape(2, 2)  # [[r0,c0],[r1,c1]]
    bx0, bx1 = float(box[0, 1]) * sx, float(box[1, 1]) * sx
    by0, by1 = float(box[0, 0]) * sy, float(box[1, 0]) * sy
    # 画布外仍保留一点，方便拖动时找得到
    if (bx1 < x0 - clip_pad or bx0 > x0 + canvas_w + clip_pad
            or by1 < y0 - clip_pad or by0 > y0 + canvas_h + clip_pad):
        return None

    props = {
        "objectType": "annotation",
        "classification": {"name": cls_name, "color": list(color)},
        "name": f"{cls_name}_{idx}",
    }
    # 可选的 DAB/阳性信息（IHC _pos.dat 有）
    ms = {}
    for k in ("dab_score", "pos", "artifact"):
        if k in e and e[k] is not None:
            try:
                ms[k] = float(e[k]) if k == "dab_score" else int(bool(e[k]))
            except Exception:
                pass
    if ms:
        props["measurements"] = ms

    if point_mode:
        cx = (bx0 + bx1) / 2.0 - x0
        cy = (by0 + by1) / 2.0 - y0
        return {
            "type": "Feature",
            "geometry": {"type": "Point", "coordinates": [round(cx, 2), round(cy, 2)]},
            "properties": props,
        }

    cnt = e.get("contour")
    if cnt is None:
        return None
    cnt = np.asarray(cnt, dtype=np.float64)
    if cnt.ndim != 2 or cnt.shape[0] < 3:
        return None
    xy = cnt * np.array([sx, sy], dtype=np.float64) - np.array([x0, y0])
    if simplify and simplify > 0:
        app = cv2.approxPolyDP(xy.reshape(-1, 1, 2).astype(np.float32),
                               float(simplify), True)
        xy = app.reshape(-1, 2).astype(np.float64)
    if xy.shape[0] < 3:
        return None

    # cellpose 轮廓偶尔自交，QuPath 会报 "Reduction failed"。
    # 用 shapely 修一次；round 之后再校验，避免 round 把有效多边形弄成自交。
    try:
        poly = Polygon(xy)
        if not poly.is_valid:
            poly = poly.buffer(0)
        ring = _ring_from_polygon(poly)
    except Exception:
        return None
    if ring is None:
        return None
    return {
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": props,
    }


def _make_features(info, sx, sy, x0, y0, canvas_w, canvas_h, simplify,
                   cls_name, color, point_mode=False, clip_pad=0):
    nuc = info["Nuclei"]
    n_total = len(nuc)
    feats = []
    for i, e in enumerate(nuc.values()):
        if i and i % 200000 == 0:
            print(f"    {cls_name}: scan {i}/{n_total}, kept {len(feats)}", flush=True)
        f = _feature_from_entry(e, sx, sy, x0, y0, canvas_w, canvas_h,
                                simplify, cls_name, color, i, point_mode, clip_pad)
        if f is not None:
            feats.append(f)
    return feats


# ---------------------------------------------------------------------------
# 读 HE / 写 tile
# ---------------------------------------------------------------------------
def _read_he_tile(he_wsi, x0, y0, w, h):
    """读 HE SVS 的 (x0,y0,w,h)；越界用白底填充。返回 RGB, mpp, (sw,sh)。"""
    import openslide
    slide = openslide.OpenSlide(he_wsi)
    sw, sh = slide.dimensions
    mpp = None
    for k in ("openslide.mpp-x", "openslide.mpp-y"):
        try:
            mpp = float(slide.properties.get(k))
            break
        except Exception:
            pass
    if not mpp:
        mpp = 0.26264
    canvas = np.full((h, w, 3), 255, dtype=np.uint8)
    sx0, sy0 = max(0, x0), max(0, y0)
    sx1, sy1 = min(sw, x0 + w), min(sh, y0 + h)
    if sx1 > sx0 and sy1 > sy0:
        region = slide.read_region((sx0, sy0), 0, (sx1 - sx0, sy1 - sy0)).convert("RGB")
        canvas[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = np.asarray(region)
    slide.close()
    return canvas, mpp, (sw, sh)


def _read_ihc_tile(ihc_wsi, he_x0, he_y0, he_w, he_h, he_base_w, he_base_h):
    """读 IHC 配准图的同一块区域，并映射到 HE tile 像素网格。

    正常配准图与 HE 的 base 尺寸相同，直接 1:1 裁剪；如果尺寸不同，
    按比例取对应区域再 resize 到 HE canvas，保证和 HE tile 像素对齐。
    """
    import zarr
    with tifffile.TiffFile(ihc_wsi) as tf:
        z = zarr.open(tf.aszarr(), mode="r")
        if not hasattr(z, "shape") and hasattr(z, "keys"):
            keys = list(z.keys())
            z = z["0"] if "0" in keys else z[keys[0]]
        ih, iw = int(z.shape[0]), int(z.shape[1])
        rx = iw / float(he_base_w)
        ry = ih / float(he_base_h)
        ix0 = int(round(he_x0 * rx))
        iy0 = int(round(he_y0 * ry))
        iw_req = max(1, int(round(he_w * rx)))
        ih_req = max(1, int(round(he_h * ry)))
        tmp = np.full((ih_req, iw_req, 3), 255, dtype=np.uint8)
        sx0, sy0 = max(0, ix0), max(0, iy0)
        sx1, sy1 = min(iw, ix0 + iw_req), min(ih, iy0 + ih_req)
        if sx1 > sx0 and sy1 > sy0:
            arr = np.asarray(z[sy0:sy1, sx0:sx1])
            if arr.ndim == 2:
                arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
            elif arr.shape[-1] == 1:
                arr = np.repeat(arr, 3, axis=2)
            elif arr.shape[-1] == 4:
                arr = arr[..., :3]
            tmp[sy0 - iy0:sy1 - iy0, sx0 - ix0:sx1 - ix0] = arr
        if (ih_req, iw_req) != (he_h, he_w):
            tmp = cv2.resize(tmp, (he_w, he_h), interpolation=cv2.INTER_AREA)
        return tmp, iw, ih, rx, ry


def _write_pyramid(path, img, mpp, meta):
    """写 QuPath 可读的 pyramid TIFF（JPEG 压缩，512 tile）。"""
    levels = [img]
    cur = img
    while min(cur.shape[:2]) > 1024 and len(levels) < 6:
        cur = cv2.resize(cur, (max(1, cur.shape[1] // 2), max(1, cur.shape[0] // 2)),
                         interpolation=cv2.INTER_AREA)
        levels.append(cur)
    px_per_cm = 1.0 / (float(mpp) * 1e-4)
    desc = json.dumps(meta, ensure_ascii=False)
    try:
        with tifffile.TiffWriter(path, bigtiff=True) as tif:
            tif.write(levels[0], tile=(512, 512), compression="jpeg",
                      compressionargs={"level": 90}, photometric="rgb",
                      resolution=(px_per_cm, px_per_cm), resolutionunit="CENTIMETER",
                      description=desc, subifds=len(levels) - 1)
            for lvl in levels[1:]:
                tif.write(lvl, tile=(512, 512), compression="jpeg",
                          compressionargs={"level": 90}, photometric="rgb",
                          subfiletype=1)
    except Exception as ex:
        print(f"[WARN] JPEG pyramid 写失败，改 zlib：{ex}", flush=True)
        with tifffile.TiffWriter(path, bigtiff=True) as tif:
            tif.write(levels[0], tile=(512, 512), compression="zlib",
                      photometric="rgb", resolution=(px_per_cm, px_per_cm),
                      resolutionunit="CENTIMETER", description=desc,
                      subifds=len(levels) - 1)
            for lvl in levels[1:]:
                tif.write(lvl, tile=(512, 512), compression="zlib",
                          photometric="rgb", subfiletype=1)
    return len(levels)


def _render_preview(tile, he_feats, ihc_feats, out_png, he_alpha=0.4, ihc_alpha=0.4):
    """静态预览：HE 红 0.4 + IHC 绿 0.4，轮廓 1px。"""
    canvas = tile.copy()
    h, w = canvas.shape[:2]

    def _polys(feats):
        out = []
        for f in feats:
            g = f["geometry"]
            if g["type"] == "Polygon":
                out.append(np.round(np.asarray(g["coordinates"][0], dtype=float)).astype(np.int32))
        return out

    for feats, color, alpha in ((he_feats, (0, 0, 255), he_alpha),
                                (ihc_feats, (0, 255, 0), ihc_alpha)):
        polys = _polys(feats)
        if polys:
            mask = np.zeros((h, w), dtype=np.uint8)
            cv2.fillPoly(mask, polys, 1)
            m = mask.astype(bool)
            c = np.array(color, dtype=np.float32)
            canvas[m] = (canvas[m].astype(np.float32) * (1.0 - alpha) + c * alpha).astype(np.uint8)
            cv2.polylines(canvas, polys, True, color, 1)
        # Point 模式
        for f in feats:
            g = f["geometry"]
            if g["type"] == "Point":
                x, y = [int(round(v)) for v in g["coordinates"]]
                cv2.circle(canvas, (x, y), 3, color, -1)

    k = 2048.0 / max(w, h)
    if k < 1.0:
        canvas = cv2.resize(canvas, (max(1, int(w * k)), max(1, int(h * k))),
                            interpolation=cv2.INTER_AREA)
    cv2.imwrite(out_png, canvas)


# ---------------------------------------------------------------------------
# QuPath 校验
# ---------------------------------------------------------------------------
_QP_VALIDATE_GROOVY = r"""
import qupath.lib.io.GsonTools
import com.google.gson.JsonParser
def input = args[0]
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
if (bad > 0) System.exit(2)
"""


def _validate_geojson(path, qupath_bin=QPATH_BIN):
    if not os.path.isfile(qupath_bin):
        print(f"[WARN] 找不到 QuPath：{qupath_bin}，跳过校验", flush=True)
        return
    with tempfile.NamedTemporaryFile("w", suffix=".groovy", delete=False,
                                     encoding="utf-8") as tf:
        tf.write(_QP_VALIDATE_GROOVY)
        groovy = tf.name
    try:
        r = subprocess.run([qupath_bin, "script", groovy, "--args", path],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=900)
        for line in r.stdout.splitlines():
            if "QP_VALIDATE" in line:
                print(line, flush=True)
        if r.returncode != 0:
            print(r.stdout[-2000:], flush=True)
            raise RuntimeError(f"QuPath 校验失败：{path}")
    finally:
        try:
            os.remove(groovy)
        except OSError:
            pass


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description="QuPath 手动拖动配准：HE tile + HE/IHC GeoJSON")
    p.add_argument("--he_wsi", required=True, help="HE 原图（.svs）")
    p.add_argument("--he_dat", required=True, help="HE dat")
    p.add_argument("--ihc_wsi", required=True, help="IHC 配准图（*_warped.ome.tiff）")
    p.add_argument("--ihc_dat", required=True, help="IHC dat（可以是 *_pos.dat）")
    p.add_argument("--out", required=True, help="输出目录")
    p.add_argument("--center-x", type=float, default=None,
                   help="tile 中心 x；单位由 --center-unit 决定，默认像素")
    p.add_argument("--center-y", type=float, default=None,
                   help="tile 中心 y；单位由 --center-unit 决定，默认像素")
    p.add_argument("--center-unit", choices=["px", "um"], default="px",
                   help="--center-x/y 的单位：px=HE level-0 像素（默认），um=微米")
    p.add_argument("--tile-size", type=int, default=5000,
                   help="核心 tile 边长（输出像素），默认 5000")
    p.add_argument("--out-mpp", type=float, default=None,
                   help="输出 tile 的 mpp；例如 0.5=20x。默认沿用 HE 的 mpp（40x 时为 0.26264）")
    p.add_argument("--margin", type=int, default=500,
                   help="四周冗余（输出像素），默认 500；输出画布 = tile+2*margin")
    p.add_argument("--overflow", type=int, default=500,
                   help="GeoJSON 额外保留到画布外的输出像素，默认 500")
    p.add_argument("--simplify", type=float, default=0.5,
                   help="轮廓简化容差（基准层像素），0=不简化，默认 0.5")
    p.add_argument("--ihc-points", action="store_true",
                   help="IHC 导出点而不是多边形（QuPath 更轻，但不如轮廓直观）")
    p.add_argument("--he-fill-alpha", type=float, default=0.4, help="预览 HE alpha，默认 0.4")
    p.add_argument("--ihc-fill-alpha", type=float, default=0.4, help="预览 IHC alpha，默认 0.4")
    p.add_argument("--no-preview", action="store_true", help="不生成预览 PNG")
    p.add_argument("--no-ihc-tile", action="store_true",
                   help="不输出 IHC 同一位置的 tile（默认输出）")
    p.add_argument("--validate", action="store_true", help="用 QuPath headless 校验 GeoJSON")
    p.add_argument("--qupath-bin", default=QPATH_BIN, help="QuPath 可执行文件")
    a = p.parse_args()

    if a.tile_size <= 0 or a.margin < 0 or a.overflow < 0:
        p.error("--tile-size 必须 >0，--margin/--overflow 必须 >=0")
    for name in ("he_fill_alpha", "ihc_fill_alpha"):
        v = getattr(a, name)
        if not 0.0 <= v <= 1.0:
            p.error(f"--{name} 必须在 0-1 之间")

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"[1/5] 读 HE tile ...", flush=True)
    # 先拿 SVS 尺寸；不能用 dat 尺寸代替，因为 SVS 才是底图
    import openslide
    _s = openslide.OpenSlide(a.he_wsi)
    he_sw, he_sh = _s.dimensions
    he_mpp_for_center = None
    for k in ("openslide.mpp-x", "openslide.mpp-y"):
        try:
            he_mpp_for_center = float(_s.properties.get(k))
            break
        except Exception:
            pass
    _s.close()
    if not he_mpp_for_center:
        he_mpp_for_center = 0.26264
    if a.center_x is None:
        cx = int(round(he_sw / 2.0))
        cx_in = float(cx)
    else:
        cx_in = float(a.center_x)
        cx = int(round(cx_in / he_mpp_for_center)) if a.center_unit == "um" else int(round(cx_in))
    if a.center_y is None:
        cy = int(round(he_sh / 2.0))
        cy_in = float(cy)
    else:
        cy_in = float(a.center_y)
        cy = int(round(cy_in / he_mpp_for_center)) if a.center_unit == "um" else int(round(cy_in))
    if a.center_unit == "um" and (a.center_x is not None or a.center_y is not None):
        print(f"    center {cx_in:.3f},{cy_in:.3f} um "
              f"-> {cx},{cy} px (mpp={he_mpp_for_center})", flush=True)
    # --tile-size/--margin/--overflow 都按“输出 tile 像素”解释。
    # 例如 --out-mpp 0.5 --tile-size 5000 会输出 5000×5000 的 20x 核心。
    out_mpp = float(a.out_mpp) if a.out_mpp is not None else float(he_mpp_for_center)
    if out_mpp <= 0:
        p.error("--out-mpp 必须 > 0")
    out_scale = float(he_mpp_for_center) / out_mpp
    out_w = a.tile_size + 2 * a.margin
    out_h = a.tile_size + 2 * a.margin
    base_canvas_w = max(1, int(round(out_w / out_scale)))
    base_canvas_h = max(1, int(round(out_h / out_scale)))
    x0 = int(round(cx - base_canvas_w / 2.0))
    y0 = int(round(cy - base_canvas_h / 2.0))
    tile, he_mpp, (he_base_w, he_base_h) = _read_he_tile(a.he_wsi, x0, y0, base_canvas_w, base_canvas_h)
    print(f"    HE SVS {he_base_w}x{he_base_h}, base mpp={he_mpp}, "
          f"base canvas=({x0},{y0}) {base_canvas_w}x{base_canvas_h}", flush=True)

    ihc_tile = None
    ihc_base_w = ihc_base_h = None
    ihc_rx = ihc_ry = None
    if not a.no_ihc_tile:
        print(f"    reading IHC tile {a.ihc_wsi}", flush=True)
        ihc_tile, ihc_base_w, ihc_base_h, ihc_rx, ihc_ry = _read_ihc_tile(
            a.ihc_wsi, x0, y0, base_canvas_w, base_canvas_h, he_base_w, he_base_h)
        print(f"    IHC base {ihc_base_w}x{ihc_base_h}, "
              f"scale to HE ({ihc_rx:.6f},{ihc_ry:.6f})", flush=True)

    if (out_w, out_h) != (base_canvas_w, base_canvas_h):
        interp = cv2.INTER_AREA if out_w < base_canvas_w else cv2.INTER_LINEAR
        tile = cv2.resize(tile, (out_w, out_h), interpolation=interp)
        if ihc_tile is not None:
            ihc_tile = cv2.resize(ihc_tile, (out_w, out_h), interpolation=interp)
    print(f"    output mpp={out_mpp:g} ({'20x' if abs(out_mpp-0.5)<1e-6 else 'custom'}), "
          f"scale={out_scale:.6f}, canvas={out_w}x{out_h}", flush=True)

    print(f"[2/5] 读 dat 并生成 GeoJSON ...", flush=True)
    print(f"    loading HE dat {a.he_dat}", flush=True)
    he_info, _ = _load_nuclei(a.he_dat)
    print(f"    loading IHC dat {a.ihc_dat}", flush=True)
    ihc_info, _ = _load_nuclei(a.ihc_dat)
    print(f"    HE n={len(he_info['Nuclei'])}, IHC n={len(ihc_info['Nuclei'])}", flush=True)
    he_sx0, he_sy0 = _scale_to_he(he_info, he_base_w, he_base_h)
    ihc_sx0, ihc_sy0 = _scale_to_he(ihc_info, he_base_w, he_base_h)
    print(f"    HE  proc->base {he_sx0:.6f},{he_sy0:.6f}", flush=True)
    print(f"    IHC proc->base {ihc_sx0:.6f},{ihc_sy0:.6f}", flush=True)

    # GeoJSON 用输出 tile 像素坐标，所以轮廓缩放还要乘 out_scale；
    # 画布原点也要从 base 像素换成输出 tile 像素。
    he_sx, he_sy = he_sx0 * out_scale, he_sy0 * out_scale
    ihc_sx, ihc_sy = ihc_sx0 * out_scale, ihc_sy0 * out_scale
    x0_out, y0_out = x0 * out_scale, y0 * out_scale
    # 用 overflow 把画布外一圈也留进来；tile 坐标仍以画布左上角为 0
    he_feats = _make_features(he_info, he_sx, he_sy, x0_out, y0_out, out_w, out_h,
                              a.simplify * out_scale, "HE", (255, 0, 0),
                              point_mode=False, clip_pad=a.overflow * out_scale)
    ihc_feats = _make_features(ihc_info, ihc_sx, ihc_sy, x0_out, y0_out, out_w, out_h,
                               a.simplify * out_scale, "IHC", (0, 255, 0),
                               point_mode=a.ihc_points, clip_pad=a.overflow * out_scale)
    print(f"    HE features={len(he_feats)}  IHC features={len(ihc_feats)}", flush=True)

    stem = f"he_tile_cx{cx}_cy{cy}_{a.tile_size}_m{a.margin}"
    if abs(out_mpp - float(he_mpp)) > 1e-9:
        stem += f"_mpp{out_mpp:g}"
    he_gj = out / f"{stem}_HE.geojson"
    ihc_gj = out / f"{stem}_IHC.geojson"
    roi_gj = out / f"{stem}_ROI.geojson"
    for path, feats in ((he_gj, he_feats), (ihc_gj, ihc_feats)):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"type": "FeatureCollection", "features": feats}, f,
                      ensure_ascii=False, separators=(",", ":"))
        print(f"    {path}  ({path.stat().st_size/1e6:.1f} MB)", flush=True)

    # 核心区域矩形；tile_size/margin 已经是输出像素，直接使用
    m = a.margin
    core_out = a.tile_size
    ring = [[m, m], [m + core_out, m], [m + core_out, m + core_out],
            [m, m + core_out], [m, m]]
    roi = {"type": "FeatureCollection", "features": [{
        "type": "Feature",
        "geometry": {"type": "Polygon", "coordinates": [ring]},
        "properties": {"objectType": "annotation",
                       "classification": {"name": "ROI", "color": [255, 255, 0]},
                       "name": f"core_{a.tile_size}"}
    }]}
    with open(roi_gj, "w", encoding="utf-8") as f:
        json.dump(roi, f, ensure_ascii=False, separators=(",", ":"))

    print(f"[3/5] 写 tile TIFF ...", flush=True)
    tif_path = out / f"{stem}.tif"
    ihc_tif_path = (out / f"{stem}_IHC_tile.tif") if ihc_tile is not None else None
    meta = {
        "he_wsi": str(pathlib.Path(a.he_wsi).resolve()),
        "he_dat": str(pathlib.Path(a.he_dat).resolve()),
        "ihc_wsi": str(pathlib.Path(a.ihc_wsi).resolve()),
        "ihc_dat": str(pathlib.Path(a.ihc_dat).resolve()),
        "he_base_w": he_base_w, "he_base_h": he_base_h, "he_mpp": he_mpp,
        "center_x": cx, "center_y": cy,
        "center_unit_input": a.center_unit,
        "center_x_input": cx_in, "center_y_input": cy_in,
        "he_mpp_for_center": he_mpp_for_center,
        "tile_size": a.tile_size, "margin": a.margin, "overflow": a.overflow,
        "canvas_x0": x0, "canvas_y0": y0,
        "base_canvas_w": base_canvas_w, "base_canvas_h": base_canvas_h,
        "canvas_w": out_w, "canvas_h": out_h,
        "out_mpp": out_mpp, "out_scale": out_scale,
        "core_x0": x0 + int(round(a.margin / out_scale)),
        "core_y0": y0 + int(round(a.margin / out_scale)),
        "core_w": int(round(a.tile_size / out_scale)),
        "core_h": int(round(a.tile_size / out_scale)),
        "core_out_x0": m, "core_out_y0": m,
        "core_out_w": core_out, "core_out_h": core_out,
        "he_proc_to_base": [he_sx0, he_sy0],
        "ihc_proc_to_base": [ihc_sx0, ihc_sy0],
        "he_proc_to_tile": [he_sx, he_sy],
        "ihc_proc_to_tile": [ihc_sx, ihc_sy],
        "geojson_note": "coordinates are output-tile pixels; full = tile / out_scale + [canvas_x0, canvas_y0]",
        "tile_file": str(tif_path.resolve()),
        "ihc_tile_file": str(ihc_tif_path.resolve()) if ihc_tif_path else None,
        "ihc_base_w": ihc_base_w, "ihc_base_h": ihc_base_h,
        "ihc_to_he_scale": [ihc_rx, ihc_ry],
    }
    nlev = _write_pyramid(str(tif_path), tile, out_mpp, meta)
    meta["pyramid_levels"] = nlev
    print(f"    {tif_path}  levels={nlev}", flush=True)
    if ihc_tif_path is not None:
        ihc_nlev = _write_pyramid(str(ihc_tif_path), ihc_tile, out_mpp, meta)
        meta["ihc_pyramid_levels"] = ihc_nlev
        print(f"    {ihc_tif_path}  levels={ihc_nlev}", flush=True)
    meta_path = out / f"{stem}_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    if not a.no_preview:
        print(f"[4/5] 写预览 ...", flush=True)
        png = out / f"{stem}_preview.png"
        _render_preview(tile, he_feats, ihc_feats, str(png),
                        a.he_fill_alpha, a.ihc_fill_alpha)
        print(f"    {png}", flush=True)
        if ihc_tile is not None:
            png_ihc = out / f"{stem}_IHC_tile_preview.png"
            _render_preview(ihc_tile, [], ihc_feats, str(png_ihc),
                            0.0, a.ihc_fill_alpha)
            print(f"    {png_ihc}", flush=True)

    if a.validate:
        print(f"[5/5] QuPath 校验 GeoJSON ...", flush=True)
        for path in (he_gj, ihc_gj, roi_gj):
            _validate_geojson(str(path), a.qupath_bin)

    print(f"\n完成，用时 {time.time()-t0:.1f}s：")
    print(f"  HE tile   : {tif_path}")
    if ihc_tif_path is not None:
        print(f"  IHC tile  : {ihc_tif_path}")
    print(f"  HE gj     : {he_gj}")
    print(f"  IHC gj    : {ihc_gj}")
    print(f"  ROI gj    : {roi_gj}")
    print(f"  meta      : {meta_path}")


if __name__ == "__main__":
    main()
