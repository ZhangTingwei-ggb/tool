import os, glob
import tifffile
from PIL import Image

svs_dir = "/home/linjiatai/桌面/image_norigid/ihc_yuan"
output_dir = "/home/linjiatai/桌面/image_norigid/ihc_yuan_thumbnail"
max_side = 1024
os.makedirs(output_dir, exist_ok=True)

for f in glob.glob(os.path.join(svs_dir, "*.tif")):
    name = os.path.splitext(os.path.basename(f))[0]
    out_path = os.path.join(output_dir, f"{name}_thumbnail.jpg")
    print(f"处理：{name}")
    try:
        with tifffile.TiffFile(f) as tif:
            # 取最低分辨率的金字塔层做缩略图
            page = tif.pages[-1]
            arr = page.asarray()
            im = Image.fromarray(arr)
            im.thumbnail((max_side, max_side))
            im.save(out_path, quality=95)
        print(f"✅ {name} 完成")
    except Exception as e:
        print(f"❌ {name} 失败：{e}")