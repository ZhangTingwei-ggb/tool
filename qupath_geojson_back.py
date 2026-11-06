#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 QuPath 在 tile 上导出的 GeoJSON 还原到整张 HE 基准层坐标。

tile 上的坐标是画布局部像素；整张坐标 = tile 坐标 + (canvas_x0, canvas_y0)。
canvas_x0/y0 从 qupath_manual_register.py 生成的 *_meta.json 读取。

用法：
  python qupath_geojson_back.py \
    --geojson <QuPath导出的.geojson> \
    --meta    <..._meta.json> \
    --out     <..._full.geojson>
"""

import argparse
import json
import pathlib


def _shift(coords, dx, dy, scale=1.0):
    if not coords:
        return coords
    if isinstance(coords[0], (int, float)):
        return [float(coords[0]) / scale + dx, float(coords[1]) / scale + dy]
    return [_shift(c, dx, dy, scale) for c in coords]


def _bbox(features):
    xs, ys = [], []
    def walk(c):
        if not c:
            return
        if isinstance(c[0], (int, float)):
            xs.append(float(c[0])); ys.append(float(c[1]))
        else:
            for z in c:
                walk(z)
    for f in features:
        g = f.get("geometry") or {}
        walk(g.get("coordinates"))
    if not xs:
        return None
    return min(xs), min(ys), max(xs), max(ys)


def main():
    p = argparse.ArgumentParser(description="tile GeoJSON -> 整张 HE 坐标 GeoJSON")
    p.add_argument("--geojson", required=True, help="QuPath 导出的 tile GeoJSON")
    p.add_argument("--meta", default=None, help="qupath_manual_register.py 生成的 *_meta.json")
    p.add_argument("--canvas-x0", type=float, default=None, help="不用 --meta 时手动给画布左上角 x")
    p.add_argument("--canvas-y0", type=float, default=None, help="不用 --meta 时手动给画布左上角 y")
    p.add_argument("--tile-scale", type=float, default=None,
                   help="tile 像素 -> 基准层像素的比例；默认从 meta 的 out_scale 读取")
    p.add_argument("--dx", type=float, default=0.0, help="额外平移 x")
    p.add_argument("--dy", type=float, default=0.0, help="额外平移 y")
    p.add_argument("--out", required=True, help="输出整张坐标 GeoJSON")
    a = p.parse_args()

    if a.meta:
        with open(a.meta, encoding="utf-8") as f:
            meta = json.load(f)
        cx0 = float(meta["canvas_x0"])
        cy0 = float(meta["canvas_y0"])
        scale = float(a.tile_scale) if a.tile_scale is not None else float(meta.get("out_scale", 1.0))
    elif a.canvas_x0 is not None and a.canvas_y0 is not None:
        cx0, cy0 = float(a.canvas_x0), float(a.canvas_y0)
        scale = float(a.tile_scale) if a.tile_scale is not None else 1.0
    else:
        p.error("需给 --meta，或同时给 --canvas-x0/--canvas-y0")
    if scale <= 0:
        p.error("--tile-scale 必须 > 0")

    with open(a.geojson, encoding="utf-8") as f:
        data = json.load(f)
    feats = data.get("features", data if isinstance(data, list) else [])
    if not feats:
        raise SystemExit("输入 GeoJSON 没有 features")

    dx = cx0 + a.dx
    dy = cy0 + a.dy
    out_feats = []
    for f in feats:
        g = f.get("geometry")
        if not g or g.get("type") not in ("Polygon", "MultiPolygon", "Point", "LineString",
                                          "MultiLineString", "MultiPoint"):
            continue
        g = dict(g)
        g["coordinates"] = _shift(g.get("coordinates"), dx, dy, scale)
        nf = dict(f)
        nf["geometry"] = g
        out_feats.append(nf)

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump({"type": "FeatureCollection", "features": out_feats}, f,
                  ensure_ascii=False, separators=(",", ":"))

    bb = _bbox(out_feats)
    print(f"features: {len(out_feats)}")
    print(f"tile scale: {scale:g} (full = tile / scale + offset)")
    print(f"offset: +({dx:.3f}, {dy:.3f})")
    if bb:
        print(f"bbox: x {bb[0]:.1f}..{bb[2]:.1f}, y {bb[1]:.1f}..{bb[3]:.1f}")
    print(f"out: {a.out}")


if __name__ == "__main__":
    main()
