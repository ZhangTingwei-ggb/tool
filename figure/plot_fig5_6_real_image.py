#!/usr/bin/env python3
"""Compose manuscript Figures 5–6 from cached, real-image predictions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import scipy.io as sio


COLORS = np.array([[180, 180, 180], [55, 108, 167], [229, 166, 52],
                   [64, 156, 96], [206, 80, 81], [145, 105, 170],
                   [52, 160, 156]], np.uint8)
NAMES = ['Background vote', 'Neutrophil', 'Epithelial', 'Lymphocyte',
         'Plasma', 'Eosinophil', 'Connective']
KEYS = ['teacher', 'kd', 'iltd']
LABELS = ['Teacher', 'Student: output KD', 'Student: KD + ILTD']
HEADERS = ['H&E', 'Ground truth', 'Teacher', 'Output KD', 'KD + ILTD']
INK = '#253244'


def read_gt(path):
    data = sio.loadmat(path)
    instances = data['inst_map'].astype(np.int32)
    types = np.zeros(int(instances.max())+1, np.uint8)
    types[np.asarray(data['id']).reshape(-1).astype(int)] = np.asarray(data['class']).reshape(-1)
    return instances, types


def boundary(instances):
    edges = np.zeros(instances.shape, bool)
    edges[:-1] |= instances[:-1] != instances[1:]
    edges[1:] |= instances[:-1] != instances[1:]
    edges[:, :-1] |= instances[:, :-1] != instances[:, 1:]
    edges[:, 1:] |= instances[:, :-1] != instances[:, 1:]
    return edges & (instances > 0)


def colored(rgb, instances, types, outline=None):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(float)
    background = np.repeat((.58*gray + 255*.42)[..., None], 3, axis=2)
    mask = instances > 0
    color = COLORS[np.clip(types, 0, 6)]
    background[mask] = .27*background[mask] + .73*color[mask]
    edges = boundary(instances)
    background[edges] = .16*background[edges] + .84*color[edges]
    if outline is not None:
        err_edge = boundary(np.where(outline[instances], instances, 0))
        err_edge = cv2.dilate(err_edge.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
        background[err_edge] = [214, 32, 42]
    return np.clip(background, 0, 255).astype(np.uint8)


def gland_overlay(rgb, instances):
    background = rgb.astype(float)*.78 + 255*.22
    background[instances > 0] = .58*background[instances > 0] + .42*np.array([48, 151, 147])
    background[boundary(instances)] = [22, 101, 101]
    return background.astype(np.uint8)


def cache_predictions(cache_dir, task, stem):
    result = {}
    for key in KEYS:
        with np.load(cache_dir/f'{task}_{stem}_{key}.npz') as archive:
            result[key] = {name: archive[name] for name in archive.files}
    return result


def compose_row(fig, panels, label, top, height, panel_width, notes=None, headers=False):
    total_height = fig.get_size_inches()[1]
    width = fig.get_size_inches()[0]
    left, gap = .015, .055
    fig.text(left/width, (top+.09)/total_height, label,
             fontsize=8.2, color=INK, va='bottom')
    for index, image in enumerate(panels):
        x = left + index*(panel_width+gap)
        ax = fig.add_axes([x/width, (top-height)/total_height,
                           panel_width/width, height/total_height])
        ax.imshow(image, interpolation='nearest')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_linewidth(.4)
            spine.set_edgecolor('#818A91')
        if headers:
            fig.text((x+panel_width/2)/width, (top+.37)/total_height,
                     HEADERS[index], ha='center', va='bottom', fontsize=8.2, color=INK)
        if notes and notes[index]:
            fig.text((x+panel_width/2)/width, (top-height-.055)/total_height,
                     notes[index], ha='center', va='top', fontsize=7.4, color=INK)


def save(fig, out, stem):
    out.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for legend in fig.legends:
        box = legend.get_window_extent(renderer)
        assert not any(box.overlaps(text.get_window_extent(renderer)) for text in fig.texts)
    for extension in ['png', 'pdf']:
        fig.savefig(out/f'{stem}.{extension}', dpi=450, facecolor='white',
                    metadata={'Creator': 'Matplotlib'})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manuscript-dir', type=Path, default=Path(
        '/media/linjiatai/086399513677BED71/zhang/gra/0.会议/ICDIP2027_投稿稿件'))
    parser.add_argument('--out', type=Path, default=Path(__file__).resolve().parent/'output')
    args = parser.parse_args()
    candidates = args.manuscript_dir/'实图对比候选'
    with (candidates/'prediction_provenance.json').open() as stream:
        provenance = json.load(stream)
    with (candidates/'candidate_index.json').open() as stream:
        index = json.load(stream)
    entries = {item['id']: item for item in index}
    with (candidates/'prediction_metrics.csv').open(newline='') as stream:
        metrics = {(row['task'], row['image'], row['model']): row
                   for row in csv.DictReader(stream)}
    inputs = {}

    def image_for(info, key):
        path = Path(info[key])
        inputs[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        return path

    with plt.rc_context({'font.family': 'DejaVu Serif', 'font.size': 8,
                         'pdf.fonttype': 42, 'ps.fonttype': 42}):
        width = 8.5 - 2*.8798611111111111 - .1
        fig = plt.figure(figsize=(width, 5.57))
        manifest_rows = []
        for index_number, (candidate, mode, top) in enumerate([
                ('N17', 'predicted_instances', 5.04),
                ('N17', 'gt_region_types', 3.55),
                ('N04', 'gt_region_types', 1.92)]):
            entry = entries[candidate]
            stem = entry['image']
            info = provenance['images']['nuclei_'+stem]
            rgb = cv2.cvtColor(cv2.imread(str(image_for(info, 'image'))), cv2.COLOR_BGR2RGB)
            instances, type_lut = read_gt(image_for(info, 'label'))
            gt_types = type_lut[instances]
            predictions = cache_predictions(candidates/'predictions', 'nuclei', stem)
            origin_x, origin_y = entry['crop_x'], entry['crop_y']
            crop_w, crop_h = entry['crop_width'], entry['crop_height']
            crop = np.s_[origin_y:origin_y+crop_h, origin_x:origin_x+crop_w]
            common = instances[crop]
            visible = np.unique(common)
            visible = visible[visible > 0]
            panels = [rgb[crop], colored(rgb[crop], common, gt_types[crop])]
            label = f'({chr(97+index_number)}) '
            row_record = {'candidate_id': candidate, 'image': stem, 'mode': mode,
                          'crop_xywh': [origin_x, origin_y, crop_w, crop_h],
                          'visible_gt_cells': len(visible)}
            notes = None
            if mode == 'predicted_instances':
                for key in KEYS:
                    pred = predictions[key]
                    panels.append(colored(rgb[crop], pred['inst'][crop], pred['type_inst'][crop]))
                label += f'Predicted nuclear instances | {stem}'
            else:
                errors = {}
                for key in KEYS:
                    votes = predictions[key]['gt_vote']
                    wrong = votes != type_lut
                    wrong[0] = False
                    errors[key] = int(wrong[visible].sum())
                    panels.append(colored(rgb[crop], common, votes[common], outline=wrong))
                label += f'Type votes on GT instances | {stem}'
                notes = ['', ''] + [f'Errors: {errors[key]}/{len(visible)}' for key in KEYS]
                kd, iltd = predictions['kd']['gt_vote'], predictions['iltd']['gt_vote']
                corrected = int(((kd[visible] != type_lut[visible]) &
                                 (iltd[visible] == type_lut[visible])).sum())
                regressed = int(((kd[visible] == type_lut[visible]) &
                                 (iltd[visible] != type_lut[visible])).sum())
                assert corrected == entry['crop_corrected_type_cells']
                assert regressed == entry['crop_regressed_type_cells']
                row_record.update({'errors': errors, 'corrected': corrected,
                                   'regressed': regressed})
            compose_row(fig, panels, label, top, 1.22, (width-.015-.015-4*.055)/5,
                        notes=notes, headers=index_number == 0)
            manifest_rows.append(row_record)
        legend = [Patch(facecolor=COLORS[i]/255, edgecolor='none', label=NAMES[i]) for i in range(7)]
        fig.legend(handles=legend, loc='lower center', bbox_to_anchor=(.5, .008),
                   ncol=4, frameon=False, fontsize=7.1,
                   handlelength=1.0, columnspacing=1.1)
        save(fig, args.out, 'fig5_nuclear_qualitative')

        fig = plt.figure(figsize=(width, 2.85))
        gland_rows = []
        for number, (candidate, top) in enumerate([('G01', 2.32), ('G07', 1.08)]):
            entry = entries[candidate]
            stem = entry['image']
            info = provenance['images']['gland_'+stem]
            rgb = cv2.cvtColor(cv2.imread(str(image_for(info, 'image'))), cv2.COLOR_BGR2RGB)
            gt = cv2.imread(str(image_for(info, 'label')), cv2.IMREAD_GRAYSCALE).astype(np.int32)
            predictions = cache_predictions(candidates/'predictions', 'gland', stem)
            panels = [rgb, gland_overlay(rgb, gt)]
            scores = {}
            for key in KEYS:
                panels.append(gland_overlay(rgb, predictions[key]['inst']))
                scores[key] = float(predictions[key]['pq'])
                assert np.isclose(scores[key], float(metrics['gland', stem, key]['pq']))
            assert np.isclose(scores['iltd']-scores['kd'], entry['delta_PQ'])
            notes = ['', ''] + [f'PQ {scores[key]:.3f}' for key in KEYS]
            panel_width = (width-.015-.015-4*.055)/5
            height = panel_width*rgb.shape[0]/rgb.shape[1]
            compose_row(fig, panels, f'({chr(97+number)}) Gland instances | {stem}',
                        top, height, panel_width, notes=notes, headers=number == 0)
            gland_rows.append({'candidate_id': candidate, 'image': stem,
                               'mode': 'full_image_predicted_instances',
                               'pq': scores, 'delta_pq': scores['iltd']-scores['kd']})
        save(fig, args.out, 'fig6_gland_qualitative')

    manifest = {'seed': provenance['seed'],
                 'selection': 'Figure 5 selects two crops illustrating typing improvements; Figure 6 shows a gland improvement and regression. These are selected illustrations, not an unbiased sample or a seed average.',
                 'figure5_rows': manifest_rows,
                'figure6_rows': gland_rows, 'source_files_sha256': inputs}
    (args.out/'qualitative_figure_sources.json').write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2))
    print('Wrote fig5_nuclear_qualitative and fig6_gland_qualitative to', args.out)


if __name__ == '__main__':
    main()
