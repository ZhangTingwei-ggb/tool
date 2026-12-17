#!/usr/bin/env python3
"""Draw Figure 1, the distillation framework (Matplotlib vector artwork)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


def draw(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    ink, teacher, student = '#253244', '#526B89', '#297E79'
    gray, gold = '#8B949E', '#A68136'

    with plt.rc_context({'font.family': 'DejaVu Serif', 'font.size': 9,
                         'mathtext.fontset': 'stix', 'pdf.fonttype': 42,
                         'ps.fonttype': 42}):
        fig, ax = plt.subplots(figsize=(9.6, 3.25))
        fig.subplots_adjust(0.01, 0.01, .99, .99)
        ax.set_xlim(0, 9.9)
        ax.set_ylim(0, 3.35)
        ax.axis('off')

        def line(points, color=gray, style='-', width=.8):
            x, y = zip(*points)
            ax.plot(x, y, color=color, lw=width, ls=style, zorder=1)

        def arrow(a, b, color=ink, style='-', width=.85):
            ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=8,
                                         color=color, lw=width, linestyle=style,
                                         shrinkA=0, shrinkB=0, zorder=2))

        def node(x, y, w, h, heading, subtitle='', edge=gray, face='white', size=9):
            ax.add_patch(FancyBboxPatch((x, y), w, h,
                                        boxstyle='round,pad=0.012,rounding_size=0.035',
                                        edgecolor=edge, facecolor=face, lw=.9, zorder=3))
            if subtitle:
                ax.text(x+w/2, y+h*.66, heading, ha='center', va='center',
                        fontsize=size, color=ink, zorder=4)
                ax.text(x+w/2, y+h*.27, subtitle, ha='center', va='center',
                        fontsize=7.5, color=edge, zorder=4)
            else:
                ax.text(x+w/2, y+h/2, heading, ha='center', va='center',
                        fontsize=size, color=ink, zorder=4, linespacing=1.4)

        ax.text(.15, 3.20, '(a) Multi-task distillation', fontsize=10,
                fontweight='bold', color=ink)
        ax.text(5.18, 3.20, '(b) Instance-level type distillation', fontsize=10,
                fontweight='bold', color=ink)
        line([(4.90, .46), (4.90, 3.02)], color='#DADEE3', width=.7)

        node(.15, 1.32, .85, .78, 'H&E\nimage', edge=gray, face='#F7F8FA', size=9)
        ax.text(.575, 1.14, '448 × 448', ha='center', fontsize=7.5, color=gray)
        line([(1.0, 1.71), (1.30, 1.71), (1.30, 2.65)])
        line([(1.30, 1.71), (1.30, .85)])
        arrow((1.30, 2.65), (1.60, 2.65), teacher)
        arrow((1.30, .85), (1.60, .85), student)
        node(1.60, 2.35, 1.35, .60, 'Teacher', 'Cerberus · frozen', teacher, '#F2F5F9')
        node(1.60, .55, 1.35, .60, 'Student', 'MBV3L / ENet', student, '#EFF7F5')
        node(3.40, 2.35, 1.15, .60, 'Dense\npredictions', edge=teacher, size=8.5)
        node(3.40, .55, 1.15, .60, 'Dense\npredictions', edge=student, size=8.5)
        arrow((2.95, 2.65), (3.40, 2.65), teacher)
        arrow((2.95, .85), (3.40, .85), student)
        node(3.40, 1.40, 1.15, .60, 'Output KD', r'$\mathcal{L}_{\mathrm{out}}$',
             gold, '#FBF8F1', size=8.5)
        arrow((3.975, 2.35), (3.975, 2.00), teacher)
        arrow((3.975, 1.15), (3.975, 1.40), student)
        ax.text(2.77, .27, 'Evaluated outputs: nuclear instances · nuclear types · gland instances',
                ha='center', fontsize=7.1, color=ink)

        node(5.25, 2.35, 1.00, .60, 'Instance\npooling', edge=teacher, size=8.2)
        node(5.25, .55, 1.00, .60, 'Instance\npooling', edge=student, size=8.2)
        arrow((4.55, 2.65), (5.25, 2.65), teacher)
        arrow((4.55, .85), (5.25, .85), student)
        ax.text(4.90, 2.77, 'types', ha='center', fontsize=7, color=teacher)
        ax.text(4.90, .68, 'types', ha='center', fontsize=7, color=student)
        node(5.25, 1.40, 1.00, .60, 'GT nucleus\ninstances', edge=gray,
             face='#F7F8FA', size=8)
        arrow((5.75, 2.00), (5.75, 2.35), gray, '--')
        arrow((5.75, 1.40), (5.75, 1.15), gray, '--')

        def distribution(x, y, values, color, label):
            for index, value in enumerate(values):
                ax.add_patch(Rectangle((x+index*.115, y), .073, value*.42,
                                       facecolor=color, edgecolor='none', zorder=3))
            line([(x-.03, y), (x+.69, y)], color=gray, width=.6)
            ax.text(x+.32, y+.51, label, ha='center', fontsize=10, color=ink)

        arrow((6.25, 2.65), (6.64, 2.65), teacher)
        arrow((6.25, .85), (6.64, .85), student)
        distribution(6.74, 2.39, [.10, .92, .24, .10, .08, .16], teacher, r'$\bar p_k^T$')
        distribution(6.74, .59, [.16, .78, .29, .13, .11, .22], student, r'$\bar p_k^S$')
        node(8.16, 1.36, 1.40, .68, 'Soft cross-entropy', r'$\mathcal{L}_{\mathrm{inst}}$',
             gold, '#FBF8F1', size=8.1)
        line([(7.48, 2.65), (8.86, 2.65)], teacher)
        arrow((8.86, 2.65), (8.86, 2.04), teacher)
        line([(7.48, .85), (8.86, .85)], student)
        arrow((8.86, .85), (8.86, 1.36), student)
        ax.text(7.58, .27, 'One probability vector per nucleus · equal instance weights',
                ha='center', fontsize=7.1, color=ink)
        ax.text(4.95, .04, 'Training: frozen teacher + annotated instances     |     Inference: student only',
                ha='center', fontsize=7.8, color=ink)

        for extension in ['png', 'pdf', 'svg']:
            fig.savefig(output/f'fig1_framework.{extension}', dpi=450,
                        bbox_inches='tight', pad_inches=.045, facecolor='white')
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'output')
    args = parser.parse_args()
    draw(args.out)
