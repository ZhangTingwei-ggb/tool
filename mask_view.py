#conda activate /home/linjiatai/miniforge3/envs/asap_env

import sys
from pathlib import Path

sys.path.append('/opt/ASAP/bin')
import multiresolutionimageinterface as mir
import numpy as np
from PIL import Image

src_dir = Path('/media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/4.he_mask/tc_mask_tif')
dst_dir = src_dir.parent / 'tc_mask_png'
dst_dir.mkdir(parents=True, exist_ok=True)

# 0背景 1肿瘤 2间质 3小叶 4坏死
# 黑    红   绿    蓝    粉
palette = np.array([[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 0, 255]], dtype=np.uint8)

files = sorted(src_dir.glob('*.tif'))
print(f'found {len(files)} tif files')

for src in files:
    dst = dst_dir / f'{src.stem}_mask.png'
    try:
        im = mir.MultiResolutionImageReader().open(str(src))
        L = min(3, im.getNumberOfLevels() - 1)
        w, h = im.getLevelDimensions(L)
        arr = im.getUCharPatch(0, 0, w, h, L)[:, :, 0]
        Image.fromarray(palette[arr]).save(dst)
        print('saved', dst)
    except Exception as e:
        print('FAILED', src, e)
