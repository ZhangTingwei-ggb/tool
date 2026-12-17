#!/usr/bin/env python3
"""Regenerate statistical Figures 2–4 from the paper's saved result tables.

No model evaluation, Excel workbook, or training run is required.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


CLASSES = ['Neutrophil', 'Epithelial', 'Lymphocyte', 'Plasma', 'Eosinophil', 'Connective']
COLORS = {'kd': '#28558A', 'iltd': '#3B8065'}


def save(fig, output, name):
    for extension in ['png', 'pdf']:
        fig.savefig(output/f'{name}.{extension}', dpi=320,
                    bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_class_f1(summary, output):
    aggregate = summary['aggregate']
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.8), sharey=True, layout='constrained')
    x = np.arange(len(CLASSES))
    bar_width = .33
    for axis, model in zip(axes, ['MBV3L', 'ENet']):
        for offset, key, color, label in [(-bar_width/2, 'O', COLORS['kd'], 'GT+O'),
                                           (bar_width/2, 'O+I', COLORS['iltd'], 'GT+O+I')]:
            values = [aggregate[f'{model}|{key}'][f'{category}-F1']['mean'] for category in CLASSES]
            errors = [aggregate[f'{model}|{key}'][f'{category}-F1']['std'] for category in CLASSES]
            axis.bar(x+offset, values, bar_width, yerr=errors, capsize=2,
                     color=color, label=label, linewidth=.4,
                     error_kw={'elinewidth': .7})
        axis.set_xticks(x, ['Neutro.', 'Epith.', 'Lymph.', 'Plasma', 'Eosino.', 'Connect.'],
                        rotation=25, ha='right')
        axis.set_title(model, fontsize=10)
        axis.set_ylim(0, 1.05)
        axis.grid(axis='y', alpha=.2)
        axis.set_axisbelow(True)
    axes[0].set_ylabel('F1 inside GT instances')
    axes[1].legend(loc='lower right', fontsize=8)
    save(fig, output, 'fig2_class_f1')


def plot_paired_pq(manuscript, output):
    records = {}
    with (manuscript/'data/paired_image_pq.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            records.setdefault(row['student'], []).append(row)
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.7), layout='constrained')
    for axis, model in zip(axes, ['MBV3L', 'ENet']):
        rows = records[model]
        x = np.asarray([float(row['output_kd_mean_pq']) for row in rows])
        y = np.asarray([float(row['output_kd_iltd_mean_pq']) for row in rows])
        axis.scatter(x, y, s=18, color=COLORS['kd'], alpha=.8,
                     edgecolors='white', linewidths=.3)
        low = min(x.min(), y.min())-.025
        high = max(x.max(), y.max())+.025
        axis.plot([low, high], [low, high], color='0.5', ls='--', lw=.8)
        axis.set_xlim(low, high)
        axis.set_ylim(low, high)
        axis.set_aspect('equal')
        axis.set_title(f'{model} (36 images)', fontsize=10)
        axis.set_xlabel('GT+O: mean nuclear PQ')
        axis.set_ylabel('GT+O+I: mean nuclear PQ')
        axis.grid(alpha=.15)
    save(fig, output, 'fig3_paired_pq')


def plot_efficiency(manuscript, summary, output):
    with (manuscript/'data/tables.json').open() as stream:
        tables = json.load(stream)
    wsi = tables['wsi']['rows']
    labels = ['Teacher', 'Student']
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.6), layout='constrained')

    for key, color, label in [('Read (min)', '#C5CCD3', 'Image read'),
                              ('Infer (min)', COLORS['kd'], 'Inference + transfer'),
                              ('Decode (min)', COLORS['iltd'], 'Patch decoding')]:
        index = {'Read (min)': 1, 'Infer (min)': 2, 'Decode (min)': 3}[key]
        current = np.asarray([float(row[index]) for row in wsi])
        if key == 'Read (min)':
            previous = np.zeros(2)
        elif key == 'Infer (min)':
            previous = np.asarray([float(row[1]) for row in wsi])
        else:
            previous = np.asarray([float(row[1])+float(row[2]) for row in wsi])
        axes[0].barh(np.arange(2), current, left=previous, label=label,
                     color=color, height=.48)
    axes[0].set_yticks(np.arange(2), labels)
    axes[0].invert_yaxis()
    axes[0].set_xlabel('Minutes over 66,426 patches')
    axes[0].legend(loc='upper center', bbox_to_anchor=(.5, 1.27), ncol=2,
                   fontsize=7, frameon=False)
    axes[0].set_xlim(0, 75)
    axes[0].grid(axis='x', alpha=.15)

    patch_rows = tables['patch']['rows']
    names = ['Parameters', 'MACs', 'Forward time', 'Total patchwise time']
    ratios = [float(patch_rows[1][1])/float(patch_rows[0][1]),
              float(summary['efficiency_ratios'][1]),
              float(patch_rows[1][3].split('±')[0])/float(patch_rows[0][3].split('±')[0]),
              float(wsi[1][4])/float(wsi[0][4])]
    axes[1].barh(np.arange(4), np.asarray(ratios)*100,
                 color=[COLORS['iltd'], COLORS['kd'], COLORS['iltd'], COLORS['kd']], height=.5)
    axes[1].set_yticks(np.arange(4), names)
    axes[1].invert_yaxis()
    axes[1].set_xlim(0, 110)
    axes[1].set_xlabel('Student cost (% of teacher)')
    for index, value in enumerate(ratios):
        axes[1].text(value*100+1.5, index, f'{value*100:.1f}%', va='center', fontsize=8)
    axes[1].grid(axis='x', alpha=.15)
    save(fig, output, 'fig4_efficiency')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manuscript-dir', type=Path, default=Path(
        '/media/linjiatai/086399513677BED71/zhang/gra/0.会议/ICDIP2027_投稿稿件'))
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'output')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.manuscript_dir/'data/summary.json').open() as stream:
        summary = json.load(stream)
    with plt.rc_context({'font.family': 'DejaVu Serif', 'font.size': 9,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'ps.fonttype': 42}):
        plot_class_f1(summary, args.out)
        plot_paired_pq(args.manuscript_dir, args.out)
        plot_efficiency(args.manuscript_dir, summary, args.out)
    print('Wrote fig2_class_f1, fig3_paired_pq, fig4_efficiency to', args.out)


if __name__ == '__main__':
    main()
