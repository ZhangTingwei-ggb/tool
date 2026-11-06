#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export original-slide-background overlays as cropped PNG tiles.

This script mirrors the whole-slide background rendering flow in inspect_dat.py,
then crops the result into smaller PNG tiles.

Example:
    python crop_wsi_overlay_png.py \
        --input /path/to/DL21-9194_2.dat \
        --wsi_dir /path/to/input_wsi \
        --output_dir /path/to/output_tiles \
        --task Nuclei \
        --crop_size 2048 \
        --overlap 256 \
        --max_inst -1
"""

import argparse
import glob
import os

import cv2
import joblib
import numpy as np
import tifffile


COLOUR_MAP = {
    "Nuclei": (0, 255, 0),
    "Gland": (0, 0, 255),
    "Lumen": (255, 0, 0),
}

# Cell-type color map for nucleus subtype annotations when the .dat stores
# different nucleus labels in the instance "type" field.
TYPE_COLOUR_MAP = {
    0: (255, 0, 0),     # red
    1: (0, 255, 0),     # green
    2: (0, 0, 255),     # blue
    3: (255, 255, 0),   # yellow
    4: (255, 0, 255),   # magenta
    5: (0, 255, 255),   # cyan
    6: (255, 140, 0),   # orange
    7: (128, 0, 128),   # purple
    8: (0, 128, 128),   # teal
    9: (128, 128, 0),   # olive
}


def _read_slide_rgb(wsi_path, target_size=None):
    """Read the main RGB image from a TIFF/SVS slide without tiatoolbox.

    Multi-page SVS files often include a macro/label thumbnail alongside the full
    resolution image. Prefer the page whose dimensions most closely match the
    target slide size or, if no target size is supplied, the largest RGB page.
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
            raise ValueError(f"No RGB image found in slide: {wsi_path}")
        candidates.sort(key=lambda x: (-x[0], x[1]))
        return candidates[0][2]


def _resize_slide_to_proc(full_img, proc_w, proc_h):
    """Resize slide to proc dimensions, preserving the original aspect ratio."""
    slide_h, slide_w = full_img.shape[:2]
    if slide_h == 0 or slide_w == 0:
        raise ValueError("Unsupported slide image size")

    scale = min(proc_w / float(slide_w), proc_h / float(slide_h))
    target_w = max(1, int(round(slide_w * scale)))
    target_h = max(1, int(round(slide_h * scale)))

    canvas = cv2.resize(full_img, (target_w, target_h), interpolation=cv2.INTER_AREA)
    if target_w != proc_w or target_h != proc_h:
        pad_w = max(0, proc_w - target_w)
        pad_h = max(0, proc_h - target_h)
        canvas = cv2.copyMakeBorder(
            canvas,
            0,
            pad_h,
            0,
            pad_w,
            cv2.BORDER_CONSTANT,
            value=(255, 255, 255),
        )
    return canvas


def load_dat(path):
    return joblib.load(path)


def find_wsi(wsi_dir, basename):
    candidates = glob.glob(os.path.join(wsi_dir, basename + ".*"))
    if not candidates:
        raise FileNotFoundError(f"WSI not found for {basename} in {wsi_dir}")
    return candidates[0]


def render_background_with_overlay(info, wsi_path, task_name, max_inst=-1):
    """Render a full-slide background and overlay selected task contours."""
    proc_h, proc_w = info["proc_dimensions"]
    base_h, base_w = info.get("base_dimensions", (proc_h, proc_w))
    full_img = _read_slide_rgb(wsi_path, target_size=(base_h, base_w))
    canvas = _resize_slide_to_proc(full_img, proc_w, proc_h)
    canvas = cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR)

    task = info.get(task_name)
    if not isinstance(task, dict):
        raise ValueError(f"Task '{task_name}' not found in .dat file")

    instances = list(task.values())
    if max_inst >= 0:
        instances = instances[:max_inst]

    for inst in instances:
        contour = np.asarray(inst.get("contour", []), dtype=np.int32)
        if contour.size == 0:
            continue

        # If the instance carries a type label, color by that label.
        inst_type = inst.get("type", None)
        if inst_type is not None:
            color = TYPE_COLOUR_MAP.get(int(inst_type), COLOUR_MAP.get(task_name, (0, 255, 0)))
        else:
            color = COLOUR_MAP.get(task_name, (0, 255, 0))

        contour = np.clip(contour, 0, np.array([proc_w - 1, proc_h - 1]))
        cv2.polylines(canvas, [contour], True, color, 1)

    return canvas


def tile_image(image, crop_size, overlap):
    """Yield (x, y, patch) tiles from an image."""
    h, w = image.shape[:2]
    step = max(1, crop_size - overlap)
    for y in range(0, h, step):
        for x in range(0, w, step):
            x1 = min(x + crop_size, w)
            y1 = min(y + crop_size, h)
            patch = image[y:y1, x:x1]
            if patch.shape[0] == 0 or patch.shape[1] == 0:
                continue

            if patch.shape[0] < crop_size or patch.shape[1] < crop_size:
                pad_h = crop_size - patch.shape[0]
                pad_w = crop_size - patch.shape[1]
                patch = cv2.copyMakeBorder(
                    patch,
                    0,
                    pad_h,
                    0,
                    pad_w,
                    cv2.BORDER_CONSTANT,
                    value=(255, 255, 255),
                )
            yield x, y, patch


def main():
    parser = argparse.ArgumentParser(description="Crop whole-slide overlays into small PNG tiles.")
    parser.add_argument("--input", required=True, help="Path to the .dat file")
    parser.add_argument("--wsi_dir", required=True, help="Directory containing the original WSI files")
    parser.add_argument("--output_dir", required=True, help="Directory to save cropped PNG tiles")
    parser.add_argument("--task", default="Nuclei", help="Task to draw (Nuclei/Gland/Lumen)")
    parser.add_argument("--crop_size", type=int, default=2048, help="Tile size for each PNG patch")
    parser.add_argument("--overlap", type=int, default=256, help="Overlap between neighboring tiles")
    parser.add_argument("--max_inst", type=int, default=-1, help="Max instances to draw; -1 means all")
    parser.add_argument("--prefix", default="tile", help="File prefix for output tiles")
    args = parser.parse_args()

    if args.crop_size <= 0:
        raise ValueError("--crop_size must be positive")
    if args.overlap < 0 or args.overlap >= args.crop_size:
        raise ValueError("--overlap must be >=0 and < crop_size")

    os.makedirs(args.output_dir, exist_ok=True)

    info = load_dat(args.input)
    basename = os.path.basename(args.input)[:-4]
    wsi_path = find_wsi(args.wsi_dir, basename)
    canvas = render_background_with_overlay(info, wsi_path, args.task, args.max_inst)

    count = 0
    for x, y, patch in tile_image(canvas, args.crop_size, args.overlap):
        out_name = f"{args.prefix}_{y}_{x}.png"
        cv2.imwrite(os.path.join(args.output_dir, out_name), patch)
        count += 1

    print(f"Rendered full-slide background overlay for task '{args.task}'")
    print(f"Saved {count} PNG tiles to: {args.output_dir}")
    print(f"Canvas size: {canvas.shape[1]} x {canvas.shape[0]}")


if __name__ == "__main__":
    main()
