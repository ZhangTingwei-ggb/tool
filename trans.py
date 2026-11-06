import openslide,os,glob

svs_dir = "/media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/0.tianjin_ihc/"
output_dir = "/media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/ihc_thumbnail"
size = (1024, 1024)

for f in glob.glob(f"{svs_dir}/*.svs"):
    name = os.path.splitext(os.path.basename(f))[0]

    #-----
    prefix, rest = name.split("-", 1)
    new_name = f"{prefix}-1{rest}"

    slide = openslide.OpenSlide(f)

    thumbnail = slide.get_thumbnail(size)

    thumbnail.save(os.path.join(output_dir, f"{new_name}_thumbnail.jpg"), quality=95)

    slide.close()