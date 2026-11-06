#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""inspect_dat.py

Dedicated viewer for Cerberus WSI instance-segmentation output (.dat).

Usage:
  inspect_dat.py [--input=<path>] [--viz] [--output=<path>] \
            [--max_inst=<n>] [--task=<name>] [--scale=<n>] \
            [--region=<x,y,w,h>] [--wsi_dir=<path>] [--mag=<mpp>] \
            [--tif] [--whole] [--whole_bg] [--whole_bg_png] \
            [--white] [--tiles] [--crop_size=<n>] [--overlap=<n>] [--prefix=<s>] \
            [--tile_size=<n>] [--downscale=<n>]
  inspect_dat.py (-h | --help)
  inspect_dat.py --version

python /media/linjiatai/086399513677BED7/zhang/tool/inspect_dat.py --input /media/linjiatai/086399513677BED7/zhang/dataset/test_out/dat --viz --output /media/linjiatai/086399513677BED7/zhang/dataset/test_out --max_inst=-1

Options:
  -h --help                 Show this string.
  --version                 Show version.
  --input=<path>            Path to a .dat file or a directory containing .dat files.
  --viz                     Draw instance contours and save to --output.
  --output=<path>           Output directory for visualizations. [default: viz_dat/]
  --max_inst=<n>            Max instances to draw per task. Use -1 to draw all. [default: -1]
  --task=<name>             Task to draw (Nuclei/Gland/Lumen). Default: all.
  --scale=<n>               Downscale for the overlay canvas when no thumbnail is found. [default: 0.5]
  --region=<x,y,w,h>        Crop a region [x, y, w, h] in proc (0.5 mpp) coords and draw at full detail.
  --wsi_dir=<path>          Directory of input WSIs (required with --region).
  --mag=<mpp>               Resolution (mpp) for reading the region. Smaller = sharper. [default: 0.5]
  --tif                     Save region output as lossless TIFF instead of PNG.
  --whole                   Render the full slide on a white canvas as a large TIFF overlay.
  --whole_bg                Render the full slide on the original WSI background and overlay contours.
  --whole_bg_png            Render the full slide on the original WSI background as a single PNG with optional downsampling.
  --white                   White-background single PNG (from dat_to_white.py). No WSI needed.
  --tiles                   WSI-background then cut into PNG tiles (from dat_to_tiles.py). Requires --wsi_dir.
  --crop_size=<n>           Tile size for --tiles mode. [default: 2048]
  --overlap=<n>             Overlap between neighboring tiles. [default: 256]
  --prefix=<s>              File prefix for --tiles output tiles. [default: tile]
  --tile_size=<n>           Tile size for whole-slide TIFF generation. [default: 4096]
  --downscale=<n>           Downscale factor for whole-slide PNG rendering. 1.0 keeps full resolution, smaller values reduce output size. [default: 0.5]

"""

import os
import glob
import joblib
import numpy as np
import cv2
import tifffile

try:
    from tqdm import tqdm
except Exception:
    tqdm = None

from docopt import docopt

# -------------------------------------------------------------------------------------------------------


def _get_dat_files(input_path):
    """Return a list of .dat file paths from a file or directory input."""
    if os.path.isfile(input_path):
        return [input_path]
    if os.path.isdir(input_path):
        return sorted(glob.glob(os.path.join(input_path, "*.dat")))
    raise FileNotFoundError("Input not found: %s" % input_path)


def _find_thumb(dat_path, basename):
    """Locate the matching thumbnail file alongside the .dat output."""
    dat_dir = os.path.dirname(dat_path)
    candidates = [
        os.path.join(dat_dir, "..", "thumb", basename + ".png"),
        os.path.join(dat_dir, "..", "..", "thumb", basename + ".png"),
        os.path.join(dat_dir, "thumb", basename + ".png"),
    ]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return None


def _report_dat(dat_path):
    """Print the structure of a single .dat file."""
    info = joblib.load(dat_path)
    print("=" * 70)
    print("File: %s" % dat_path)
    print("=" * 70)
    for key, value in info.items():
        if isinstance(value, dict):
            print("  %-14s dict, %d instances" % (key, len(value)))
        elif isinstance(value, np.ndarray):
            print("  %-14s ndarray %s = %s" % (key, value.shape, value))
        else:
            print("  %-14s %s = %s" % (key, type(value).__name__, value))

    # show fields of the first instance in the first task dict found
    for key, value in info.items():
        if isinstance(value, dict) and len(value) > 0:
            inst = list(value.values())[0]
            print("  -- first %s instance fields --" % key)
            for k, v in inst.items():
                if hasattr(v, "shape"):
                    print("     %-10s shape=%s dtype=%s" % (k, v.shape, v.dtype))
                else:
                    print("     %-10s %s = %s" % (k, type(v).__name__, v))
            break
    print()
    return info


def _iter_progress(items, desc):
    """Return tqdm-wrapped iterator when available."""
    if tqdm is None:
        return items
    return tqdm(items, desc=desc, leave=False)


def _read_slide_rgb(wsi_path, target_size=None):
    """Read the main RGB image from a TIFF/SVS slide without tiatoolbox.

    Some SVS files are multi-page TIFFs with a macro/label thumbnail in addition
    to the main slide image. Prefer the largest RGB page, and if target_size is
    provided, prefer the page whose dimensions best match it.
    """
    candidates = []
    with tifffile.TiffFile(wsi_path) as tif:
        for page in tif.pages:
            try:
                img = page.asarray()
            except Exception:
                continue
            if img is None:
                continue
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            elif img.ndim == 3 and img.shape[2] == 4:
                img = img[:, :, :3]
            elif img.ndim == 3 and img.shape[2] == 1:
                img = np.repeat(img, 3, axis=2)
            if img.ndim == 3 and img.shape[2] in (3, 4):
                h, w = img.shape[:2]
                area = h * w
                if target_size is not None:
                    th, tw = target_size
                    target_delta = abs(h - th) + abs(w - tw)
                else:
                    target_delta = 0
                candidates.append((area, -target_delta, img.astype(np.uint8, copy=False)))
        if not candidates:
            raise ValueError("No RGB image found in slide: %s" % wsi_path)
        candidates.sort(key=lambda x: (-x[0], x[1]))
        return candidates[0][2]


def _draw_dat(info, thumb_path, output_path, max_inst, tasks, scale):
    """Draw instance contours onto the thumbnail and save the overlay."""
    if thumb_path is not None:
        canvas = cv2.imread(thumb_path)
        sx = canvas.shape[1] / float(info["proc_dimensions"][1])
        sy = canvas.shape[0] / float(info["proc_dimensions"][0])
    else:
        print("  [WARNING] thumbnail not found, using white canvas as background")
        proc_h, proc_w = info["proc_dimensions"]
        canvas = np.full(
            (int(proc_h * scale), int(proc_w * scale), 3), 255, dtype=np.uint8
        )
        sx, sy = scale, scale

    colour_map = {
        "Nuclei": (0, 255, 0),
        "Gland": (0, 0, 255),
        "Lumen": (255, 0, 0),
    }
    for task in tasks:
        if task not in info or not isinstance(info[task], dict):
            print("  [%s] not found, skipped" % task)
            continue
        colour = colour_map.get(task, (255, 255, 0))
        instances = list(info[task].values())
        if max_inst >= 0:
            instances = instances[:max_inst]
        count = 0
        for inst in _iter_progress(instances, f"[{task}]"):
            pts = (inst["contour"] * np.array([sx, sy])).astype(np.int32)
            cv2.polylines(canvas, [pts], True, colour, 1)
            count += 1
        print("  [%s] drew %d instances" % (task, count))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, canvas)
    print("Saved overlay: %s" % output_path)


def _draw_region(info, wsi_dir, wsi_basename, region, mag, output_path, max_inst, tasks):
    """Crop a high-resolution region from the WSI and overlay instances inside it.

    Region coordinates are given in proc (0.5 mpp) space. The background is read
    directly from the input WSI at resolution `mag` (mpp), so smaller `mag` yields
    a sharper, less blurred result than using the thumbnail.
    """
    wsi_candidates = glob.glob(os.path.join(wsi_dir, wsi_basename + ".*"))
    if not wsi_candidates:
        raise FileNotFoundError(
            "WSI not found for %s in %s" % (wsi_basename, wsi_dir)
        )

    try:
        from tiatoolbox.wsicore.wsireader import WSIReader

        wsi_reader = WSIReader.open(input_img=wsi_candidates[0])
        rx, ry, rw, rh = region
        bounds = [rx, ry, rx + rw, ry + rh]
        region_img = wsi_reader.read_bounds(bounds, resolution=mag, units="mpp")
        if isinstance(region_img, tuple):
            region_img, out_bounds = region_img
            origin_x, origin_y = out_bounds[0], out_bounds[1]
        else:
            origin_x, origin_y = rx, ry
        sf = 0.5 / mag
        canvas = cv2.cvtColor(region_img, cv2.COLOR_RGB2BGR)
    except Exception:
        print("  [WARN] tiatoolbox not available; falling back to TIFF crop path")
        full_img = _read_slide_rgb(wsi_candidates[0])
        proc_h, proc_w = info["proc_dimensions"]
        slide_h, slide_w = full_img.shape[:2]
        if slide_h == 0 or slide_w == 0:
            raise ValueError("Unsupported slide image size for %s" % wsi_candidates[0])
        scale_x = slide_w / float(proc_w)
        scale_y = slide_h / float(proc_h)
        rx, ry, rw, rh = region
        x0 = max(0, int(rx * scale_x))
        y0 = max(0, int(ry * scale_y))
        x1 = min(slide_w, int((rx + rw) * scale_x))
        y1 = min(slide_h, int((ry + rh) * scale_y))
        region_img = full_img[y0:y1, x0:x1]
        canvas = cv2.cvtColor(region_img, cv2.COLOR_RGB2BGR)
        origin_x, origin_y = x0, y0
        sf = 1.0

    colour_map = {
        "Nuclei": (0, 255, 0),
        "Gland": (0, 0, 255),
        "Lumen": (255, 0, 0),
    }
    for task in tasks:
        if task not in info or not isinstance(info[task], dict):
            print("  [%s] not found, skipped" % task)
            continue
        colour = colour_map.get(task, (255, 255, 0))
        instances = list(info[task].values())
        if max_inst >= 0:
            instances = instances[:max_inst]
        count = 0
        for inst in _iter_progress(instances, f"[{task}]"):
            contour = inst["contour"]
            # quick reject instances outside the region (proc coords)
            c_min = contour.min(axis=0)
            c_max = contour.max(axis=0)
            if c_max[0] < rx or c_min[0] > rx + rw:
                continue
            if c_max[1] < ry or c_min[1] > ry + rh:
                continue
            pts = ((contour - np.array([origin_x, origin_y])) * sf).astype(np.int32)
            cv2.polylines(canvas, [pts], True, colour, 1)
            count += 1
        print("  [%s] drew %d instances in region" % (task, count))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, canvas)
    print("Saved region overlay: %s" % output_path)


def _draw_whole_slide_tiff(info, output_path, max_inst, tasks, tile_size=4096):
    """Render the full slide overlay as a single TIFF image.

    This is intended for large SVS inputs where a full-size PNG is impractical.
    The TIFF is saved in BigTIFF mode so it can handle very large slide dimensions.
    The drawing is done in memory on the full proc canvas; for extremely large
    slides, this requires substantial RAM.
    """
    proc_h, proc_w = info["proc_dimensions"]
    canvas = np.full((proc_h, proc_w, 3), 255, dtype=np.uint8)

    colour_map = {
        "Nuclei": (0, 255, 0),
        "Gland": (0, 0, 255),
        "Lumen": (255, 0, 0),
    }

    total = 0
    for task in tasks:
        if task not in info or not isinstance(info[task], dict):
            print("  [%s] not found, skipped" % task)
            continue
        colour = colour_map.get(task, (255, 255, 0))
        instances = list(info[task].values())
        if max_inst >= 0:
            instances = instances[:max_inst]
        count = 0
        for inst in _iter_progress(instances, f"[{task}]"):
            contour = inst["contour"]
            if contour.size == 0:
                continue
            pts = contour.astype(np.int32)
            pts[:, 0] = np.clip(pts[:, 0], 0, proc_w - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, proc_h - 1)
            cv2.polylines(canvas, [pts], True, colour, 1)
            count += 1
        total += count
        print("  [%s] drew %d instances on full slide" % (task, count))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    tifffile.imwrite(
        output_path,
        canvas,
        bigtiff=True,
        photometric="rgb",
        compression="zlib",
        tile=(tile_size, tile_size),
    )
    print("Saved whole-slide overlay TIFF: %s" % output_path)
    print("  [INFO] full-slide canvas size = %d x %d (approx %.2f MB raw RGB)" % (
        proc_w,
        proc_h,
        (proc_w * proc_h * 3) / 1024.0 / 1024.0,
    ))


def _draw_whole_slide_background(
    info, wsi_dir, wsi_basename, output_path, max_inst, tasks, tile_size=4096, mag=0.5
):
    """Render the full WSI background in native/base coordinates and overlay contours."""
    wsi_candidates = glob.glob(os.path.join(wsi_dir, wsi_basename + ".*"))
    if not wsi_candidates:
        raise FileNotFoundError(
            "WSI not found for %s in %s" % (wsi_basename, wsi_dir)
        )

    proc_h, proc_w = info["proc_dimensions"]
    base_h, base_w = info.get("base_dimensions", [proc_h, proc_w])
    scale_x = float(base_w) / float(proc_w)
    scale_y = float(base_h) / float(proc_h)

    try:
        from tiatoolbox.wsicore.wsireader import WSIReader

        wsi_reader = WSIReader.open(input_img=wsi_candidates[0])
        full_img = wsi_reader.read_bounds([0, 0, base_w, base_h], resolution=mag, units="mpp")
        if isinstance(full_img, tuple):
            full_img, _ = full_img
        canvas = cv2.cvtColor(full_img, cv2.COLOR_RGB2BGR)
        print("  [INFO] using tiatoolbox WSIReader background path")
    except Exception:
        print("  [WARN] tiatoolbox unavailable; using direct TIFF background path")
        full_img = _read_slide_rgb(wsi_candidates[0], target_size=(base_h, base_w))
        slide_h, slide_w = full_img.shape[:2]
        if slide_h == 0 or slide_w == 0:
            raise ValueError("Unsupported slide image size for %s" % wsi_candidates[0])
        scale = min(base_w / float(slide_w), base_h / float(slide_h))
        target_w = max(1, int(round(slide_w * scale)))
        target_h = max(1, int(round(slide_h * scale)))
        canvas = cv2.resize(full_img, (target_w, target_h), interpolation=cv2.INTER_AREA)
        if target_w != base_w or target_h != base_h:
            pad_w = max(0, base_w - target_w)
            pad_h = max(0, base_h - target_h)
            canvas = cv2.copyMakeBorder(
                canvas,
                0,
                pad_h,
                0,
                pad_w,
                cv2.BORDER_CONSTANT,
                value=(255, 255, 255),
            )
        print("  [INFO] resized slide background to %dx%d for overlay" % (canvas.shape[1], canvas.shape[0]))

    type_colour_map = {
        0: (255, 0, 0),
        1: (0, 255, 0),
        2: (0, 0, 255),
        3: (255, 255, 0),
        4: (255, 0, 255),
        5: (0, 255, 255),
        6: (255, 140, 0),
        7: (128, 0, 128),
        8: (0, 128, 128),
        9: (128, 128, 0),
    }

    for task in tasks:
        if task not in info or not isinstance(info[task], dict):
            print("  [%s] not found, skipped" % task)
            continue
        colour_map = {
            "Nuclei": (0, 255, 0),
            "Gland": (0, 0, 255),
            "Lumen": (255, 0, 0),
        }
        instances = list(info[task].values())
        if max_inst >= 0:
            instances = instances[:max_inst]
        count = 0
        for inst in _iter_progress(instances, f"[{task}]"):
            contour = inst["contour"]
            if contour.size == 0:
                continue
            pts = contour.astype(np.float32)
            pts[:, 0] *= scale_x
            pts[:, 1] *= scale_y
            pts = np.clip(pts, 0, np.array([base_w - 1, base_h - 1])).astype(np.int32)
            inst_type = int(inst.get("type", -1))
            colour = type_colour_map.get(inst_type, colour_map.get(task, (255, 255, 0)))
            cv2.polylines(canvas, [pts], True, colour, 1)
            count += 1
        print("  [%s] drew %d instances on WSI background" % (task, count))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    tifffile.imwrite(
        output_path,
        canvas,
        bigtiff=True,
        photometric="rgb",
        compression="zlib",
        tile=(tile_size, tile_size),
    )
    print("Saved full-slide WSI background overlay TIFF: %s" % output_path)
    print("  [INFO] full-slide background canvas size = %d x %d (approx %.2f MB raw RGB)" % (
        base_w,
        base_h,
        (base_w * base_h * 3) / 1024.0 / 1024.0,
    ))


def _draw_whole_slide_background_png(
    info, wsi_dir, wsi_basename, output_path, max_inst, tasks, downscale=1.0, mag=0.5
):
    """Render a downsampled full-slide PNG on the original WSI background."""
    wsi_candidates = glob.glob(os.path.join(wsi_dir, wsi_basename + ".*"))
    if not wsi_candidates:
        raise FileNotFoundError(
            "WSI not found for %s in %s" % (wsi_basename, wsi_dir)
        )

    proc_h, proc_w = info["proc_dimensions"]
    base_h, base_w = info.get("base_dimensions", [proc_h, proc_w])

    if downscale <= 0:
        raise ValueError("--downscale must be positive")

    target_w = max(1, int(round(base_w * downscale)))
    target_h = max(1, int(round(base_h * downscale)))
    print("  [INFO] rendering PNG at %dx%d (downscale=%.3f)" % (target_w, target_h, downscale))

    full_img = _read_slide_rgb(wsi_candidates[0], target_size=(base_h, base_w))
    slide_h, slide_w = full_img.shape[:2]
    if slide_h == 0 or slide_w == 0:
        raise ValueError("Unsupported slide image size for %s" % wsi_candidates[0])

    scale = min(base_w / float(slide_w), base_h / float(slide_h))
    resized_w = max(1, int(round(slide_w * scale)))
    resized_h = max(1, int(round(slide_h * scale)))
    canvas = cv2.resize(full_img, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    if resized_w != base_w or resized_h != base_h:
        pad_w = max(0, base_w - resized_w)
        pad_h = max(0, base_h - resized_h)
        canvas = cv2.copyMakeBorder(
            canvas,
            0,
            pad_h,
            0,
            pad_w,
            cv2.BORDER_CONSTANT,
            value=(255, 255, 255),
        )
    canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)

    if downscale != 1.0:
        canvas = cv2.resize(canvas, (target_w, target_h), interpolation=cv2.INTER_AREA)

    scale_x = (base_w / float(proc_w)) * downscale
    scale_y = (base_h / float(proc_h)) * downscale

    type_colour_map = {
        0: (255, 0, 0),
        1: (0, 255, 0),
        2: (0, 0, 255),
        3: (255, 255, 0),
        4: (255, 0, 255),
        5: (0, 255, 255),
        6: (255, 140, 0),
        7: (128, 0, 128),
        8: (0, 128, 128),
        9: (128, 128, 0),
    }

    for task in tasks:
        if task not in info or not isinstance(info[task], dict):
            print("  [%s] not found, skipped" % task)
            continue
        colour_map = {
            "Nuclei": (0, 255, 0),
            "Gland": (0, 0, 255),
            "Lumen": (255, 0, 0),
        }
        instances = list(info[task].values())
        if max_inst >= 0:
            instances = instances[:max_inst]
        count = 0
        for inst in _iter_progress(instances, f"[{task}]"):
            contour = inst["contour"].astype(np.float32)
            if contour.size == 0:
                continue
            contour[:, 0] *= scale_x
            contour[:, 1] *= scale_y
            pts = np.clip(contour, 0, np.array([target_w - 1, target_h - 1])).astype(np.int32)
            inst_type = int(inst.get("type", -1))
            colour = type_colour_map.get(inst_type, colour_map.get(task, (255, 255, 0)))
            cv2.polylines(canvas, [pts], True, colour, 1)
            count += 1
        print("  [%s] drew %d instances on downsampled WSI background" % (task, count))

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, canvas)
    print("Saved full-slide WSI background overlay PNG: %s" % output_path)
    print("  [INFO] output PNG size = %d x %d" % (canvas.shape[1], canvas.shape[0]))


def _draw_white_png(info, output_path, max_inst, tasks):
    """White-background single PNG (ported from dat_to_white.py)."""
    proc_h, proc_w = info["proc_dimensions"]
    canvas = np.ones((proc_h, proc_w, 3), dtype=np.uint8) * 255
    colour_map = {"Nuclei": (0, 255, 0), "Gland": (0, 0, 255), "Lumen": (255, 0, 0)}
    type_colour_map = {0: (255, 0, 0), 1: (0, 255, 0), 2: (0, 0, 255),
        3: (255, 255, 0), 4: (255, 0, 255), 5: (0, 255, 255),
        6: (255, 140, 0), 7: (128, 0, 128), 8: (0, 128, 128), 9: (128, 128, 0)}
    for task in tasks:
        if task not in info or not isinstance(info[task], dict):
            print("  [%s] not found, skipped" % task)
            continue
        instances = list(info[task].values())
        if max_inst >= 0:
            instances = instances[:max_inst]
        for inst in _iter_progress(instances, f"[{task}]"):
            contour = np.asarray(inst.get("contour", []), dtype=np.int32)
            if contour.size == 0:
                continue
            colour = type_colour_map.get(int(inst.get("type", -1)),
                colour_map.get(task, (0, 255, 0)))
            contour = np.clip(contour, 0, np.array([proc_w - 1, proc_h - 1]))
            cv2.polylines(canvas, [contour], True, colour, 1)
        print("  [%s] drew on white background" % task)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    cv2.imwrite(output_path, canvas)
    print("Saved white-background overlay: %s" % output_path)


def _render_wsi_proc_canvas(info, wsi_dir, wsi_basename, max_inst, tasks):
    """WSI background resized to proc size + contours (ported from dat_to_tiles.py)."""
    wsi_candidates = glob.glob(os.path.join(wsi_dir, wsi_basename + ".*"))
    if not wsi_candidates:
        raise FileNotFoundError("WSI not found for %s in %s" % (wsi_basename, wsi_dir))
    proc_h, proc_w = info["proc_dimensions"]
    base_h, base_w = info.get("base_dimensions", (proc_h, proc_w))
    full_img = _read_slide_rgb(wsi_candidates[0], target_size=(base_h, base_w))
    slide_h, slide_w = full_img.shape[:2]
    scale = min(proc_w / float(slide_w), proc_h / float(slide_h))
    target_w = max(1, int(round(slide_w * scale)))
    target_h = max(1, int(round(slide_h * scale)))
    canvas = cv2.resize(full_img, (target_w, target_h), interpolation=cv2.INTER_AREA)
    if target_w != proc_w or target_h != proc_h:
        canvas = cv2.copyMakeBorder(canvas, 0, max(0, proc_h - target_h),
            0, max(0, proc_w - target_w), cv2.BORDER_CONSTANT, value=(255, 255, 255))
    canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)
    colour_map = {"Nuclei": (0, 255, 0), "Gland": (0, 0, 255), "Lumen": (255, 0, 0)}
    type_colour_map = {0: (255, 0, 0), 1: (0, 255, 0), 2: (0, 0, 255),
        3: (255, 255, 0), 4: (255, 0, 255), 5: (0, 255, 255),
        6: (255, 140, 0), 7: (128, 0, 128), 8: (0, 128, 128), 9: (128, 128, 0)}
    for task in tasks:
        if task not in info or not isinstance(info[task], dict):
            print("  [%s] not found, skipped" % task)
            continue
        instances = list(info[task].values())
        if max_inst >= 0:
            instances = instances[:max_inst]
        for inst in _iter_progress(instances, f"[{task}]"):
            contour = np.asarray(inst.get("contour", []), dtype=np.int32)
            if contour.size == 0:
                continue
            colour = type_colour_map.get(int(inst.get("type", -1)),
                colour_map.get(task, (0, 255, 0)))
            contour = np.clip(contour, 0, np.array([proc_w - 1, proc_h - 1]))
            cv2.polylines(canvas, [contour], True, colour, 1)
    return canvas


def _save_tiles(canvas, output_dir, prefix, crop_size, overlap):
    os.makedirs(output_dir, exist_ok=True)
    step = max(1, crop_size - overlap)
    h, w = canvas.shape[:2]
    count = 0
    for y in range(0, h, step):
        for x in range(0, w, step):
            x1, y1 = min(x + crop_size, w), min(y + crop_size, h)
            patch = canvas[y:y1, x:x1]
            if patch.shape[0] < crop_size or patch.shape[1] < crop_size:
                patch = cv2.copyMakeBorder(patch, 0, crop_size - patch.shape[0],
                    0, crop_size - patch.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
            cv2.imwrite(os.path.join(output_dir, f"{prefix}_{y}_{x}.png"), patch)
            count += 1
    print("Saved %d PNG tiles to: %s" % (count, output_dir))


# -------------------------------------------------------------------------------------------------------

if __name__ == "__main__":
    args = docopt(__doc__, version="Cerberus DAT Viewer")

    if args["--input"] is None:
        raise SystemExit("[ERROR] --input is required. Run with --help for usage.")

    dat_files = _get_dat_files(args["--input"])
    tasks = [args["--task"]] if args["--task"] else ["Nuclei", "Gland", "Lumen"]
    max_inst = int(args["--max_inst"])
    if args["--whole_bg"] and max_inst == 500:
        print("  [INFO] --whole_bg was requested without an explicit --max_inst; using -1 to draw all nuclei/annotations.")
        max_inst = -1
    scale = float(args["--scale"])

    region = None
    if args["--region"] is not None:
        region = [int(v) for v in args["--region"].split(",")]
        if len(region) != 4:
            raise SystemExit("[ERROR] --region must be x,y,w,h")
        if args["--wsi_dir"] is None:
            raise SystemExit(
                "[ERROR] --region requires --wsi_dir=<directory of input WSIs>"
            )

    region_ext = ".tif" if args["--tif"] else ".png"
    whole_tiff = bool(args["--whole"])
    whole_bg = bool(args["--whole_bg"])
    whole_bg_png = bool(args["--whole_bg_png"])
    white_mode = bool(args["--white"])
    tiles_mode = bool(args["--tiles"])
    tile_size = int(args["--tile_size"])
    downscale = float(args["--downscale"])
    crop_size = int(args["--crop_size"] or 2048)
    overlap = int(args["--overlap"] or 0)
    prefix = args["--prefix"] or "tile"
    if tile_size <= 0:
        raise SystemExit("[ERROR] --tile_size must be positive")
    if downscale <= 0:
        raise SystemExit("[ERROR] --downscale must be positive")

    for dat_file in dat_files:
        info = _report_dat(dat_file)
        if args["--viz"]:
            basename = os.path.basename(dat_file)[:-4]
            if region is not None:
                out_file = os.path.join(
                    args["--output"],
                    "%s_region_%d_%d%s"
                    % (basename, region[0], region[1], region_ext),
                )
                _draw_region(
                    info,
                    args["--wsi_dir"],
                    basename,
                    region,
                    float(args["--mag"]),
                    out_file,
                    max_inst,
                    tasks,
                )
            elif whole_bg_png:
                if args["--wsi_dir"] is None:
                    raise SystemExit(
                        "[ERROR] --whole_bg_png requires --wsi_dir=<directory of input WSIs>"
                    )
                out_file = os.path.join(args["--output"], basename + "_whole_bg_overlay.png")
                _draw_whole_slide_background_png(
                    info,
                    args["--wsi_dir"],
                    basename,
                    out_file,
                    max_inst,
                    tasks,
                    downscale=downscale,
                    mag=float(args["--mag"]),
                )
            elif whole_bg:
                if args["--wsi_dir"] is None:
                    raise SystemExit(
                        "[ERROR] --whole_bg requires --wsi_dir=<directory of input WSIs>"
                    )
                out_file = os.path.join(args["--output"], basename + "_whole_bg_overlay.tif")
                _draw_whole_slide_background(
                    info,
                    args["--wsi_dir"],
                    basename,
                    out_file,
                    max_inst,
                    tasks,
                    tile_size=tile_size,
                    mag=float(args["--mag"]),
                )
            elif whole_tiff:
                out_file = os.path.join(args["--output"], basename + "_whole_overlay.tif")
                _draw_whole_slide_tiff(
                    info,
                    out_file,
                    max_inst,
                    tasks,
                    tile_size=tile_size,
                )
            elif white_mode:
                out_file = os.path.join(args["--output"], basename + "_white.png")
                _draw_white_png(info, out_file, max_inst, tasks)
            elif tiles_mode:
                if args["--wsi_dir"] is None:
                    raise SystemExit(
                        "[ERROR] --tiles requires --wsi_dir=<directory of input WSIs>"
                    )
                if crop_size <= 0:
                    raise SystemExit("[ERROR] --crop_size must be positive")
                if overlap < 0 or overlap >= crop_size:
                    raise SystemExit("[ERROR] --overlap must be >=0 and < crop_size")
                canvas = _render_wsi_proc_canvas(info, args["--wsi_dir"], basename, max_inst, tasks)
                _save_tiles(canvas, os.path.join(args["--output"], basename + "_tiles"),
                    prefix, crop_size, overlap)
            else:
                thumb_path = _find_thumb(dat_file, basename)
                out_file = os.path.join(
                    args["--output"], basename + "_overlay.png"
                )
                _draw_dat(info, thumb_path, out_file, max_inst, tasks, scale)
