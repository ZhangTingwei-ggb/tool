import sys, os, glob
sys.path.append('/opt/ASAP/bin')
import multiresolutionimageinterface as mir
import numpy as np, cv2

SRC = '/media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/4.he_mask/tc_mask_tif'
DST = '/media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/4.he_mask/tc_mask_png_only_tc'
os.makedirs(DST, exist_ok=True)

reader = mir.MultiResolutionImageReader()
tifs = sorted(glob.glob(os.path.join(SRC, '*.tif')))
print('found', len(tifs), 'tifs')
for tif in tifs:
    stem = os.path.splitext(os.path.basename(tif))[0]
    img = reader.open(tif)
    # 用 level 2（约 7374x5603，WSI 的 1/16），不要用最低层 level 4（460x350）。
    # hover_net 用 mask.shape[0]/wsi_proc_shape[0] 做缩放，再用 164px 的 patch
    # 输出区去采样 mask；mask 太小会让 164px 塌成 <1 个 mask 像素（rint 后
    # 变 0/1），导致 patch 按粗网格被整体保留/丢弃，出现规则网格状空白。
    # level 2 下 164px ≈ 10 个 mask 像素，筛选才稳定。
    lv = 2
    d = img.getLevelDimensions(lv)
    a = np.array(img.getUCharPatch(0, 0, d[0], d[1], lv)).squeeze()
    tumor = np.where(a == 1, 255, 0).astype(np.uint8)   # 只取肿瘤 class 1
    out = os.path.join(DST, stem + '.png')
    cv2.imwrite(out, tumor)
    print(stem, 'tumor_px', int((a == 1).sum()))
