import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from pathlib import Path
import numpy as np

img_count = 0
add = 12

for i in range(0, 20):

    img_dir = Path(r"/media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/reg_ihc_thumbnail")

    img_paths = sorted(img_dir.glob('*.jpg'))[img_count:img_count+add]

    img_count = img_count+add

    fig, ax = plt.subplots(3, 4, figsize=(16, 12), dpi=512, layout='constrained') 

    for ax, path in zip(ax.flatten(), img_paths):
        img = mpimg.imread(path)
        ax.imshow(img)
        ax.set_title(f'{path.name}', fontsize=10)
        ax.axis('off')

    plt.savefig(f'/media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/thumbnail_0-19/thumbnail_{i*add}-{min((i+1)*add, len(list(img_dir.glob("*.jpg"))))}.png')
    #plt.show()
