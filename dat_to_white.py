#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export annotations on white background as a single PNG image.

Example:
    python draw_annotations_white_bg.py \
        --input /media/linjiatai/086399513677BED7/zhang/model/cerberus/infer_dataset/output_wsi/test1/dat/DL21-9194_2.dat \
        --output /path/to/output.png \
        --task Nuclei \
        --max_inst -1
"""

import argparse
import os

import cv2
import joblib
import numpy as np


COLOUR_MAP = {
    "Nuclei": (0, 255, 0),
    "Gland": (0, 0, 255),
    "Lumen": (255, 0, 0),
}

TYPE_COLOUR_MAP = {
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


def load_dat(path):
    return joblib.load(path, mmap_mode='r')


def render_white_bg_with_overlay(info, task_name, max_inst=-1):
    """Render annotations on a white background."""
    proc_h, proc_w = info["proc_dimensions"]
    canvas = np.ones((proc_h, proc_w, 3), dtype=np.uint8) * 255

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

        inst_type = inst.get("type", None)
        if inst_type is not None:
            color = TYPE_COLOUR_MAP.get(int(inst_type), COLOUR_MAP.get(task_name, (0, 255, 0)))
        else:
            color = COLOUR_MAP.get(task_name, (0, 255, 0))

        contour = np.clip(contour, 0, np.array([proc_w - 1, proc_h - 1]))
        cv2.polylines(canvas, [contour], True, color, 1)

    return canvas


def main():
    parser = argparse.ArgumentParser(description="Draw annotations on white background as a single PNG.")
    parser.add_argument("--input", required=True, help="Path to the .dat file")
    parser.add_argument("--output", required=True, help="Output PNG file path")
    parser.add_argument("--task", default="Nuclei", help="Task to draw (Nuclei/Gland/Lumen)")
    parser.add_argument("--max_inst", type=int, default=-1, help="Max instances to draw; -1 means all")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    info = load_dat(args.input)
    canvas = render_white_bg_with_overlay(info, args.task, args.max_inst)

    cv2.imwrite(args.output, canvas)

    print(f"Saved white-background overlay to: {args.output}")
    print(f"Canvas size: {canvas.shape[1]} x {canvas.shape[0]}")


if __name__ == "__main__":
    main()
