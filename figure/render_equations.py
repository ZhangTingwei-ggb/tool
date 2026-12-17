#!/usr/bin/env python3
"""Render the six manuscript equations with Matplotlib MathText."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image


EQUATIONS = {
    1: r'\mathcal{L}=\mathcal{L}_{\mathrm{sup}}+\alpha\mathcal{L}_{\mathrm{out}}+\lambda\mathcal{L}_{\mathrm{inst}}',
    2: r'D_{\mathrm{CS}}(p,q)=-\ln\frac{\sum_c p_cq_c}{\sqrt{(\sum_c p_c^2)(\sum_c q_c^2)}}',
    3: r'\bar p_k^{\,r}(c)=\frac{1}{|I_k|}\sum_{u\in I_k}p_r(c\mid u),\quad r\in\{S,T\}',
    4: r'\mathcal{L}_{\mathrm{inst}}=-\frac{1}{K}\sum_{k=1}^{K}\sum_c\bar p_k^{\,T}(c)\ln[\max(\bar p_k^{\,S}(c),\epsilon)]',
    5: r'S_{\mathrm{val}}=0.5\,\mathrm{mPQ}^{+}+0.5\,\mathrm{F1}_{\mathrm{macro}}',
    6: r'\mathrm{PQ}=\frac{\sum_{(g,p)\in\mathrm{TP}}\mathrm{IoU}(g,p)}{\mathrm{TP}+0.5\,\mathrm{FP}+0.5\,\mathrm{FN}}',
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'output/equations')
    parser.add_argument('--dpi', type=int, default=600)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context({'mathtext.fontset': 'stix', 'font.family': 'STIXGeneral'}):
        for number, expression in EQUATIONS.items():
            math_to_image('$'+expression+'$', str(args.out/f'eq{number}.png'),
                          prop=FontProperties(size=11), dpi=args.dpi, color='black')
    print(f'Wrote {len(EQUATIONS)} equation images to {args.out}')


if __name__ == '__main__':
    main()
