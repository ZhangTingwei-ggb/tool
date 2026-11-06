#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""inspect_tissue.py

Dedicated viewer for Cerberus WSI tissue-classification output (.mat).

Usage:
  inspect_tissue.py [--input=<path>] [--viz] [--output=<path>] [--cmap=<name>] [--dpi=<n>]
  inspect_tissue.py (-h | --help)
  inspect_tissue.py --version

Options:
  -h --help                 Show this string.
  --version                 Show version.
  --input=<path>            Path to a .mat file or a directory containing .mat files.
  --viz                     Render the pclass map as a colour image and save to --output.
  --output=<path>           Output directory for visualizations. [default: viz_tissue/]
  --cmap=<name>             Matplotlib colormap name. [default: tab10]
  --dpi=<n>                 Output image DPI. [default: 150]

"""

import os
import glob
import scipy.io as sio
import numpy as np

from docopt import docopt

# -------------------------------------------------------------------------------------------------------


def _get_mat_files(input_path):
    """Return a list of .mat file paths from a file or directory input."""
    if os.path.isfile(input_path):
        return [input_path]
    if os.path.isdir(input_path):
        return sorted(glob.glob(os.path.join(input_path, "*.mat")))
    raise FileNotFoundError("Input not found: %s" % input_path)


def _report_mat(mat_path):
    """Print the structure and class distribution of a single .mat file."""
    mat = sio.loadmat(mat_path)
    print("=" * 70)
    print("File: %s" % mat_path)
    print("=" * 70)
    for key, value in mat.items():
        if key.startswith("__"):
            continue
        print("  %-10s shape=%s dtype=%s" % (key, value.shape, value.dtype))
        if value.ndim == 2:
            classes, counts = np.unique(value, return_counts=True)
            total = counts.sum()
            for c, n in zip(classes, counts):
                print("     class %-4s %10d px (%.2f%%)" % (c, n, 100.0 * n / total))
    print()
    return mat


def _viz_mat(mat, output_path, cmap_name, dpi):
    """Render the pclass map as a coloured image and save."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pclass = mat["pclass"]
    plt.figure(figsize=(12, 12))
    plt.imshow(pclass, cmap=cmap_name, vmin=0, vmax=8)
    plt.colorbar()
    plt.axis("off")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()
    print("Saved pclass image: %s" % output_path)


# -------------------------------------------------------------------------------------------------------

if __name__ == "__main__":
    args = docopt(__doc__, version="Cerberus Tissue Viewer")

    if args["--input"] is None:
        raise SystemExit("[ERROR] --input is required. Run with --help for usage.")

    for mat_file in _get_mat_files(args["--input"]):
        mat = _report_mat(mat_file)
        if args["--viz"]:
            basename = os.path.basename(mat_file)[:-4]
            out_file = os.path.join(args["--output"], basename + "_pclass.png")
            _viz_mat(mat, out_file, args["--cmap"], int(args["--dpi"]))
