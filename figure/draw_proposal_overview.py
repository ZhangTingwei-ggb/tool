#!/usr/bin/env python3
"""Research overview with real pathology tiles and cached model outputs.

No training or inference is run. The reference paper informs the panel-based
layout only; all displayed tissue images come from the project's own datasets.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
import numpy as np
import scipy.io as sio
from PIL import Image


ROOT = Path('/media/linjiatai/086399513677BED71/zhang')
PAPER = ROOT / 'gra/0.会议/ICDIP2027_投稿稿件'
REPORT = ROOT / 'gra/1.开题报告'
INK, GRAY = '#253244', '#71808D'
BLUE, TEAL, GOLD = '#4773A0', '#278C81', '#AD8033'
PURPLE, CORAL = '#8769A2', '#B56B5A'
COLORS = np.array([[180, 180, 180], [55, 108, 167], [229, 166, 52],
                   [64, 156, 96], [206, 80, 81], [145, 105, 170],
                   [52, 160, 156]], dtype=np.uint8)


def rgb(path):
    return np.asarray(Image.open(path).convert('RGB'))


def boundary(inst):
    b = np.zeros(inst.shape, bool)
    b[:-1] |= inst[:-1] != inst[1:]
    b[1:] |= inst[:-1] != inst[1:]
    b[:, :-1] |= inst[:, :-1] != inst[:, 1:]
    b[:, 1:] |= inst[:, :-1] != inst[:, 1:]
    return b & (inst > 0)


def instance_colors(inst):
    """Deterministic colors encode IDs, never cell types."""
    rng = np.random.default_rng(73)
    lut = rng.integers(55, 240, (int(inst.max()) + 1, 3), dtype=np.uint8)
    lut[0] = [248, 248, 251]
    out = lut[inst]
    out[boundary(inst)] = [255, 255, 255]
    return out


def type_colors(inst, types):
    out = np.full((*inst.shape, 3), 248, dtype=np.uint8)
    out[inst > 0] = COLORS[types[inst > 0]]
    out[boundary(inst)] = [255, 255, 255]
    return out


def gland_overlay(image, inst):
    out = image.astype(float) * .88 + 255 * .12
    mask = inst > 0
    out[mask] = out[mask] * .57 + np.array([53, 155, 145]) * .43
    out[boundary(inst)] = [20, 109, 102]
    return np.uint8(np.clip(out, 0, 255))


def dab_signal(image):
    """Ruifrok-style optical-density decomposition; display only, no threshold."""
    stains = np.array([[.650, .704, .286], [.072, .990, .105], [.268, .570, .776]])
    od = -np.log((image.astype(float) + 1.0) / 256.0)
    signal = np.maximum(od @ np.linalg.inv(stains), 0)[..., 2]
    vmax = max(float(np.percentile(signal, 99.5)), 1e-6)
    a = np.clip(signal / vmax, 0, 1)[..., None]
    return np.uint8(255 * (1 - a) + np.array([112, 70, 35]) * a)


def prepare_assets(args):
    sources = {}

    def source(path):
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    candidates = args.manuscript_dir / '实图对比候选'
    provenance = json.loads(source(candidates / 'prediction_provenance.json').read_text())
    ninfo = provenance['images']['nuclei_glas_23']
    ginfo = provenance['images']['gland_testA_1']
    image = rgb(source(ninfo['image']))
    label = sio.loadmat(source(ninfo['label']))['inst_map'].astype(np.int32)
    # This fixed crop is an illustration, not a claim of representative accuracy.
    ncrop = np.s_[74:298, 112:336]
    gimage = rgb(source(ginfo['image']))
    gcrop = np.s_[0:522, 0:775]
    assets = {'he': image[ncrop], 'gland_he': gimage[gcrop]}
    for name in ['teacher', 'iltd']:
        nf = source(candidates / f'predictions/nuclei_glas_23_{name}.npz')
        gf = source(candidates / f'predictions/gland_testA_1_{name}.npz')
        with np.load(nf) as z:
            assets[f'{name}_nuclei'] = instance_colors(z['inst'][ncrop])
            assets[f'{name}_types'] = type_colors(z['inst'][ncrop], z['type_inst'][ncrop])
        with np.load(gf) as z:
            assets[f'{name}_gland'] = gland_overlay(gimage, z['inst'])[gcrop]
    # A real small field with only fully visible GT nuclei, for the pooling inset.
    gt = label[150:270, 200:320]
    assets['gt_instances'] = instance_colors(gt)
    assets['gt_he'] = image[150:270, 200:320]

    ihc_record = json.loads(source(args.ihc_sources).read_text())
    records = [source(item['path']) for item in ihc_record['sources']]
    ihc = rgb(records[0])
    he = rgb(records[1])
    contour_data = json.loads(records[4].read_text())
    candidate = ihc.copy()
    # Existing prototype contours, not predictions from the proposed student.
    for feature in contour_data.get('features', []):
        geom = feature.get('geometry') or {}
        if geom.get('type') == 'Polygon' and geom.get('coordinates'):
            coords = np.rint(geom['coordinates'][0]).astype(np.int32)
            cv2.polylines(candidate, [coords], True, (32, 168, 148), 2, cv2.LINE_AA)
    # Identical coordinate crop shows the actual registered tissue pair.
    icrop = np.s_[180:780, 180:780]
    assets.update(ihc=ihc[icrop], ihc_he=he[icrop],
                  ihc_candidates=candidate[icrop], dab=dab_signal(ihc)[icrop])
    args.out.mkdir(parents=True, exist_ok=True)
    asset_dir = args.out / 'assets'
    asset_dir.mkdir(exist_ok=True)
    for name, array in assets.items():
        Image.fromarray(array).save(asset_dir / f'{name}.png')
    manifest = {
        'purpose': 'Overall research plan; real images illustrate inputs/outputs, not a new evaluation.',
        'nuclei_crop_xywh': [112, 74, 224, 224],
        'gt_inset_crop_xywh': [200, 150, 120, 120],
        'ihc_crop_xywh': [180, 180, 600, 600],
        'prediction_cache_seed': provenance['seed'],
        'nuclear_output_maps': 'Cached teacher and MobileNetV3-Large + output KD + ILTD predictions.',
        'gland_output_maps': 'Cached GlaS testA_1 teacher and student predictions; separate image/task.',
        'ihc_contours': 'Existing prototype output; not GT and not lightweight-student evaluation.',
        'dab': 'Display-only optical-density decomposition; per-image percentile scaling, no positivity threshold.',
        'bar_charts': 'Schematic seven-channel probability vectors; not recovered model probabilities.',
        'source_files_sha256': sources,
    }
    (args.out / 'proposal_overview_sources.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    return assets


def draw(args, assets):
    font_path = Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        family = font_manager.FontProperties(fname=font_path).get_name()
    else:
        family = 'WenQuanYi Zen Hei'
    with plt.rc_context({'font.family': family, 'font.size': 12,
                         'mathtext.fontset': 'stix', 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'svg.fonttype': 'none'}):
        fig, ax = plt.subplots(figsize=(12.6, 8.82))
        fig.subplots_adjust(0, 0, 1, 1)
        ax.set(xlim=(0, 180), ylim=(0, 126))
        ax.axis('off')
        text_boxes = []

        def text(x, y, label, size=12, color=INK, ha='center', va='center', weight='normal', **kw):
            t = ax.text(x, y, label, fontsize=size, color=color, ha=ha, va=va,
                        fontweight=weight, linespacing=1.25, zorder=6, **kw)
            text_boxes.append(t)
            return t

        def box(x, y, w, h, label='', color=GRAY, face='white', size=12, dashed=False, lw=1):
            ax.add_patch(FancyBboxPatch((x, y), w, h,
                         boxstyle='round,pad=0.10,rounding_size=1.1',
                         ec=color, fc=face, lw=lw, ls='--' if dashed else '-', zorder=2))
            if label:
                text(x + w / 2, y + h / 2, label, size=size)

        def route(points, color=INK, dashed=False, arrow=True, width=1.05):
            if len(points) > 2:
                xx, yy = zip(*points[:-1])
                ax.plot(xx, yy, color=color, lw=width, ls='--' if dashed else '-', zorder=3)
            a, b = points[-2:]
            if arrow:
                ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=10,
                             lw=width, color=color, ls='--' if dashed else '-',
                             shrinkA=0, shrinkB=0, zorder=3))
            else:
                ax.plot(*zip(a, b), color=color, lw=width, ls='--' if dashed else '-', zorder=3)

        def image(name, x, y, w, h=None, edge=GRAY):
            h = w if h is None else h
            arr = assets[name]
            # Preserve aspect ratio; a white frame prevents distortion.
            ih, iw = arr.shape[:2]
            scale = min(w / iw, h / ih)
            dw, dh = iw * scale, ih * scale
            dx, dy = x + (w - dw) / 2, y + (h - dh) / 2
            ax.add_patch(Rectangle((x, y), w, h, fc='white', ec=edge, lw=.7, zorder=3))
            ax.imshow(arr, extent=(dx, dx + dw, dy, dy + dh), interpolation='nearest', zorder=4)

        def encoder(x, y, w, h, label, color, frozen=False):
            pts = [(x, y - 1.0), (x + w, y + 1.4), (x + w, y + h - 1.4), (x, y + h + 1.0)]
            ax.add_patch(Polygon(pts, fc=matplotlib.colors.to_rgba(color, .15), ec=color,
                                 lw=1.2, ls='--' if frozen else '-', zorder=4))
            text(x + w / 2, y + h / 2, label, size=12, weight='bold')

        # (a) Two training lanes: the reference's actual tissue + modular network style.
        box(2, 63, 176, 60, color='#BCC7D2', face='#FCFDFE', lw=1.15)
        text(5, 119, '(a) 轻量多任务知识蒸馏', 15, ha='left', weight='bold')
        text(175, 119, '多任务学习 + 教师—学生知识迁移', 10.5, GRAY, ha='right')
        image('he', 6, 97, 17)
        image('gland_he', 6, 73, 17)
        text(14.5, 94.5, '核图像 · Lizard', 10)
        text(14.5, 70.5, '腺体图像 · GlaS', 10)
        route([(23, 105.5), (28, 105.5), (28, 108), (34, 108)], BLUE)
        route([(23, 81.5), (28, 81.5), (28, 78.5), (34, 78.5)], TEAL)
        route([(28, 81.5), (28, 108)], GRAY, arrow=False)
        encoder(35, 102, 23, 11, 'Cerberus\n教师模型', BLUE, True)
        text(46.5, 115.5, '冻结参数', 10, BLUE)
        encoder(35, 73, 23, 11, '轻量编码器\n学生模型', TEAL)
        text(61, 88.5, 'MobileNetV3-Large / ENet', 10.3, TEAL)
        for base, color in [(101, BLUE), (72, TEAL)]:
            route([(58, base + 6.5), (63, base + 6.5)], color)
            ax.plot([63, 63], [base + 1.6, base + 11.4], c=color, lw=1, zorder=3)
            for offset, title, face in [(9.6, '核实例头', '#E5ECF6'),
                                         (4.8, '核类型头', '#F0EAF6'),
                                         (0, '腺体实例头', '#E5F1E9')]:
                yy = base + offset
                route([(63, yy + 1.8), (66, yy + 1.8)], color)
                box(66, yy, 24, 3.6, title, color, face, 10.5, lw=.8)
                route([(90, yy + 1.8), (94, yy + 1.8)], color, arrow=False)
            ax.plot([94, 94], [base + 1.8, base + 11.4], color=color, lw=1, zorder=3)
            route([(94, base + 6.5), (98, base + 6.5)], color)
        for x, title in [(99, '核实例'), (116, '核类型'), (133, '腺体实例')]:
            text(x + 7, 115.5, title, 10.5)
        for prefix, yy in [('teacher', 100.5), ('iltd', 71.5)]:
            for task, xx in [('nuclei', 99), ('types', 116), ('gland', 133)]:
                image(prefix + '_' + task, xx, yy, 14)
        box(101, 91.5, 44, 5, r'输出蒸馏 KD  $L_{\mathrm{KD}}$', GOLD, '#FFF6E5', 11)
        for x in [106, 123, 140]:
            route([(x, 100.4), (x, 96.6)], BLUE, True)
            route([(x, 85.6), (x, 91.4)], TEAL, True)
        box(152, 88.5, 22, 13, '实例级类型\n蒸馏 ILTD\n详见 (b)', PURPLE, '#F4EEF8', 11)
        route([(130.2, 107.5), (131.5, 107.5), (131.5, 116.9),
               (151, 116.9), (151, 105.5), (163, 105.5), (163, 101.6)], BLUE, True)
        route([(130.2, 78.5), (131.5, 78.5), (131.5, 69.5),
               (151, 69.5), (151, 81), (163, 81), (163, 88.4)], TEAL, True)
        text(163, 75, '核类型输出', 10, PURPLE)
        box(35, 65, 55, 5, r'真实标注监督 GT  $L_{\mathrm{GT}}$', GRAY, '#F1F3F5', 11)
        route([(46.5, 70.1), (46.5, 72)], GRAY, True)
        text(122, 67.5, '多任务输出示例来自已有预测缓存', 9.5, GRAY)

        # (b) GT masks are real; probability bars are explicitly schematic.
        box(2, 7.5, 74, 50, color='#C6B7D2', face='#FEFCFF', lw=1.1)
        text(5, 53.8, '(b) 实例级类型蒸馏机制', 14, ha='left', weight='bold')
        image('gt_instances', 7, 29.5, 20, edge=PURPLE)
        text(17, 26.5, '真实核实例标注', 10.5)
        text(17, 20.8, '同一核区域\n分别汇聚师生概率', 10, GRAY)
        route([(27.2, 39.5), (31, 39.5)], PURPLE)
        box(31, 33, 17, 13, '核内概率\n平均池化', PURPLE, '#F1EAF6', 11)
        route([(48.2, 39.5), (51, 39.5)], PURPLE)
        text(61.2, 49, '池化分布（示意）', 9.7)
        vals_t = [.02, .04, .67, .10, .08, .03, .06]
        vals_s = [.03, .05, .53, .14, .10, .06, .09]
        for y, vals, color, lab in [(41.5, vals_t, BLUE, r'$\overline{p}^{T}_{k}$'),
                                     (32.5, vals_s, TEAL, r'$\overline{p}^{S}_{k}$')]:
            text(52, y + 3.2, lab, 12, color)
            for i, v in enumerate(vals):
                ax.add_patch(Rectangle((55 + i * 2.1, y), 1.45, v * 7.1, fc=color, ec='none', zorder=4))
            ax.plot([54.7, 69.3], [y, y], c=GRAY, lw=.6)
        box(33, 13.5, 37, 10, '逐核等权软交叉熵\n' + r'$L_{\mathrm{ILTD}}$', PURPLE, '#F1EAF6', 11)
        route([(70.5, 43), (72.5, 43), (72.5, 18.5), (70.1, 18.5)], BLUE, True)
        route([(62, 32.5), (62, 23.6)], TEAL, True)
        text(7, 10.5, '实例掩膜仅训练期使用；推理时仅保留学生', 9.1, GRAY, ha='left')

        # (c) Actual paired IHC tissue; proposed model integration is conceptual.
        box(80, 7.5, 98, 50, color='#A9CBC5', face='#FCFEFD', lw=1.1)
        text(83, 53.8, '(c) 目标组织适配与 IHC 量化（拟开展）', 14, ha='left', weight='bold')
        image('ihc_he', 83, 35.5, 14)
        image('ihc', 100, 35.5, 14)
        text(90, 33, 'H&E', 10)
        text(107, 33, 'IHC', 10)
        route([(114.2, 42.5), (117.5, 42.5)], TEAL)
        box(118, 35.5, 22, 14, '目标身份适配\n轻量学生', TEAL, '#E6F3EF', 11)
        route([(140.2, 42.5), (144, 42.5)], TEAL)
        image('ihc_candidates', 145, 35.5, 14)
        text(152, 33, '候选核（原型）', 9.1)
        text(98.5, 51, '配准与区域对应', 9.0, GRAY)
        # The trained student transfers to target adaptation, not to GT masks.
        route([(35, 73), (32, 71), (32, 60.5), (129, 60.5), (129, 57.7)], TEAL, True)
        text(130.8, 60.5, '学生迁移', 9.5, TEAL, ha='left', va='bottom')
        route([(152, 35.4), (152, 29.5), (90, 29.5), (90, 26.5)], TEAL)
        image('dab', 83, 12.5, 14)
        text(90, 10, 'DAB 信号', 9.4)
        route([(97.2, 19.5), (102, 19.5)], GOLD)
        box(103, 12.5, 28, 14, '核内信号采样\n开发集阈值校准\n阳性判定', GOLD, '#FFF6E5', 10.5)
        route([(131.2, 19.5), (135, 19.5)], TEAL)
        box(136, 12.5, 38, 14, '', TEAL, '#E6F3EF')
        text(155, 23, '目标细胞阳性比例', 11, weight='bold')
        text(155, 17, r'$P_{\mathrm{pos}}=\dfrac{N_{\mathrm{pos}}}{N_{\mathrm{eval}}}\times100\%$', 15)
        text(90, 30.4, '同域图块', 8.7, GRAY)

        text(3, 4.4, '实线：图像与预测流    虚线：训练监督 / 知识迁移    病理图像为真实样本；分布条为机制示意', 9.7, GRAY, ha='left')
        text(3, 1.7, 'IHC 候选轮廓来自既有原型；目标身份适配与轻量模型量化验证仍需开展。', 9.5, GRAY, ha='left')

        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        canvas_bbox = fig.bbox
        for t in text_boxes:
            b = t.get_window_extent(renderer)
            if b.x0 < canvas_bbox.x0 - 1 or b.x1 > canvas_bbox.x1 + 1 or b.y0 < canvas_bbox.y0 - 1 or b.y1 > canvas_bbox.y1 + 1:
                raise RuntimeError(f'Text outside canvas: {t.get_text()}')
        stem = '图1_总体研究思路_实图框架'
        for ext in ['png', 'pdf', 'svg']:
            fig.savefig(args.out / f'{stem}.{ext}', dpi=args.dpi, facecolor='white')
        fig.savefig(args.out / 'preview.png', dpi=160, facecolor='white')
        plt.close(fig)
        print('Wrote', args.out / stem, '(PNG, PDF, SVG)')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manuscript-dir', type=Path, default=PAPER)
    parser.add_argument('--ihc-sources', type=Path, default=ROOT / 'gra/硕士毕业材料/07_图表与证据/ihc_example_sources.json')
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent / 'output/proposal_overview')
    parser.add_argument('--dpi', type=int, default=600)
    args = parser.parse_args()
    draw(args, prepare_assets(args))


if __name__ == '__main__':
    main()
