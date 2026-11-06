'''
python rgb_mark.py \
    --input_dir test/input \
    --output_dir test/output \
    --threshold 10
'''

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


# ============================================================
# 9类病理组织定义
# ============================================================
#
# Mask ID    类别               英文含义              标准颜色
# ----------------------------------------------------------------
#    0       background         Background           白色
#
#    1       abnormal_epi       Abnormal Epithelial  红色
#
#    2       normal_epi         Normal Epithelial    黄色
#
#    3       inflammatory       Inflammatory         深蓝色
#
#    4       muscle             Muscle               绿色
#
#    5       stroma             Stroma               橙色
#
#    6       debris             Debris               紫色
#
#    7       mucous             Mucus                淡蓝
#
#    8       adipose            Adipose              灰色
#
#   255       Unknown            未匹配颜色
#
# ============================================================


# ============================================================
# 1. 类别名称
# ============================================================

CLASS_NAMES = {
    0: "background",
    1: "abnormal_epi",
    2: "normal_epi",
    3: "inflammatory",
    4: "muscle",
    5: "stroma",
    6: "debris",
    7: "mucous",
    8: "adipose",
}


# ============================================================
# 2. RGB颜色定义
# ============================================================
#
# 注意：
# 同一个类别可能有多个RGB颜色。
# 这些颜色最终都会映射到同一个Mask ID。
#
# 例如：
#
# (255, 0, 0)  ─┐
#               ├──> abnormal_epi -> ID 1
# (255, 0, 0)  ─┘
#
# ============================================================

COLOR_MAP = {
    0: [(255, 255, 255)],    # background, 白
    1: [(255, 0, 0)],        # abnormal_epi, 红
    2: [(255, 255, 0)],      # normal_epi, 黄
    3: [(0, 0, 255)],        # inflammatory, 深蓝
    4: [(0, 255, 0)],        # muscle, 绿
    5: [(255, 97, 0)],       # stroma, 橙
    6: [(160, 32, 240)],     # debris, 紫
    7: [(0, 255, 255)],      # mucous, 淡蓝
    8: [(192, 192, 192)],    # adipose, 灰
}


# ============================================================
# 3. 建立标准RGB颜色列表
# ============================================================

STANDARD_RGB = []
STANDARD_IDS = []

for class_id, colors in COLOR_MAP.items():

    for color in colors:

        STANDARD_RGB.append(color)
        STANDARD_IDS.append(class_id)


STANDARD_RGB = np.array(
    STANDARD_RGB,
    dtype=np.uint8
)

STANDARD_IDS = np.array(
    STANDARD_IDS,
    dtype=np.uint8
)


# ============================================================
# 4. 建立RGB → ID的精确匹配字典
# ============================================================

RGB_TO_ID = {}

for class_id, colors in COLOR_MAP.items():

    for color in colors:

        if color in RGB_TO_ID:

            raise ValueError(
                f"RGB颜色 {color} 被重复定义！"
            )

        RGB_TO_ID[color] = class_id


# ============================================================
# 5. RGB → Lab
# ============================================================

def rgb_to_lab(rgb):
    """
    RGB uint8数组 → Lab

    参数
    ----
    rgb : np.ndarray
        shape = (H, W, 3)

    返回
    ----
    lab : np.ndarray
        shape = (H, W, 3)
    """

    bgr = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2BGR
    )

    lab = cv2.cvtColor(
        bgr,
        cv2.COLOR_BGR2LAB
    )

    return lab.astype(np.float32)


# ============================================================
# 6. 标准RGB → Lab
# ============================================================

STANDARD_LAB = rgb_to_lab(
    STANDARD_RGB.reshape(
        1,
        -1,
        3
    )
).reshape(
    -1,
    3
)


# ============================================================
# 7. 单张RGB图 → ID Mask
# ============================================================

def convert_image(
    input_path,
    output_path,
    threshold=10
):
    """
    将单张RGB标注图转换成0~8的类别ID Mask。

    参数
    ----
    input_path : str / Path
        RGB标注图路径

    output_path : str / Path
        输出ID Mask路径

    threshold : float
        Lab最近颜色匹配阈值

    返回
    ----
    dict
        当前图片的统计信息
    """

    # ========================================================
    # 读取RGB图像
    # ========================================================

    image = Image.open(
        input_path
    ).convert("RGB")

    rgb = np.array(image)

    h, w, _ = rgb.shape

    total_pixels = h * w

    # ========================================================
    # 初始化Mask
    #
    # 255 = Unknown
    # ========================================================

    mask = np.full(
        (h, w),
        255,
        dtype=np.uint8
    )

    # ========================================================
    # 第一阶段
    # 精确RGB匹配
    # ========================================================

    exact_count = 0

    for color, class_id in RGB_TO_ID.items():

        color_array = np.array(
            color,
            dtype=np.uint8
        )

        matched = np.all(
            rgb == color_array,
            axis=2
        )

        mask[matched] = class_id

        exact_count += np.sum(matched)

    # ========================================================
    # 第二阶段
    # Lab最近颜色匹配
    # ========================================================

    unknown = mask == 255

    approximate_count = 0
    remaining_unknown_colors = []

    if np.any(unknown):

        # 逐块处理，避免大图一次性生成 (N, 20, 3) 的巨大距离矩阵
        y_all, x_all = np.where(unknown)
        chunk_size = 200_000

        for start in range(0, len(y_all), chunk_size):

            y = y_all[start:start + chunk_size]
            x = x_all[start:start + chunk_size]

            unknown_rgb = rgb[y, x]

            # RGB → Lab
            unknown_lab = rgb_to_lab(
                unknown_rgb.reshape(
                    -1,
                    1,
                    3
                )
            ).reshape(
                -1,
                3
            )

            # ----------------------------------------------------
            # 计算每个未知像素与20个标准颜色的Lab距离
            # ----------------------------------------------------

            diff = (
                unknown_lab[:, None, :]
                -
                STANDARD_LAB[None, :, :]
            )

            distances = np.sqrt(
                np.sum(
                    diff ** 2,
                    axis=2
                )
            )

            # 最近标准颜色
            nearest_index = np.argmin(
                distances,
                axis=1
            )

            # 最近距离
            nearest_distance = np.min(
                distances,
                axis=1
            )

            # ----------------------------------------------------
            # 判断是否在阈值以内
            # ----------------------------------------------------

            valid = (
                nearest_distance <= threshold
            )

            # 将符合条件的像素转换成类别ID
            mask[
                y[valid],
                x[valid]
            ] = STANDARD_IDS[
                nearest_index[valid]
            ]

            approximate_count += int(np.sum(valid))

            # ----------------------------------------------------
            # 统计仍然无法匹配的颜色
            # ----------------------------------------------------

            still_unknown = ~valid

            if np.any(still_unknown):
                remaining_unknown_colors.append(
                    unknown_rgb[still_unknown]
                )

        if remaining_unknown_colors:

            unknown_colors = np.concatenate(
                remaining_unknown_colors,
                axis=0
            )

            unique_colors, counts = np.unique(
                unknown_colors,
                axis=0,
                return_counts=True
            )

            # 按数量从大到小排序
            order = np.argsort(
                counts
            )[::-1]

            print()
            print(
                "⚠ 无法匹配的颜色（最多显示20种）："
            )

            for index in order[:20]:

                color = tuple(
                    unique_colors[index]
                )

                count = counts[index]

                print(
                    f"    RGB {color}: "
                    f"{count:,} pixels"
                )

    # ========================================================
    # 统计Unknown
    # ========================================================

    unknown_count = np.sum(
        mask == 255
    )

    # ========================================================
    # 打印匹配统计
    # ========================================================

    print()
    print("=" * 70)
    print(
        f"文件: {input_path.name}"
    )
    print("=" * 70)

    print(
        f"总像素:       {total_pixels:,}"
    )

    print(
        f"精确匹配:     "
        f"{exact_count:,} "
        f"({exact_count / total_pixels * 100:.4f}%)"
    )

    print(
        f"近似匹配:     "
        f"{approximate_count:,} "
        f"({approximate_count / total_pixels * 100:.4f}%)"
    )

    print(
        f"未知像素:     "
        f"{unknown_count:,} "
        f"({unknown_count / total_pixels * 100:.4f}%)"
    )

    # ========================================================
    # 类别统计
    # ========================================================

    print()
    print("类别像素统计")
    print("-" * 70)

    for class_id, name in CLASS_NAMES.items():

        count = np.sum(
            mask == class_id
        )

        percentage = (
            count
            /
            total_pixels
            *
            100
        )

        print(
            f"{class_id:2d}  "
            f"{name:30s} "
            f"{count:12,} "
            f"({percentage:7.3f}%)"
        )

    # ========================================================
    # 保存ID Mask
    # ========================================================

    Image.fromarray(
        mask
    ).save(
        output_path
    )

    print()
    print(
        f"输出: {output_path}"
    )

    return {
        "total": int(total_pixels),
        "exact": int(exact_count),
        "approximate": int(approximate_count),
        "unknown": int(unknown_count),
    }


# ============================================================
# 8. 批量转换
# ============================================================

def batch_convert(
    input_dir,
    output_dir,
    threshold=10
):
    """
    批量将RGB GT转换成类别ID Mask。

    参数
    ----
    input_dir : str
        RGB GT文件夹

    output_dir : str
        输出ID Mask文件夹

    threshold : float
        Lab最近颜色匹配阈值
    """

    input_dir = Path(
        input_dir
    )

    output_dir = Path(
        output_dir
    )

    # 创建输出目录
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # 支持的图片格式
    extensions = {
        ".png",
        ".jpg",
        ".jpeg",
        ".tif",
        ".tiff",
    }

    # 获取图片
    image_files = sorted([
        p
        for p in input_dir.iterdir()
        if p.is_file()
        and p.suffix.lower()
        in extensions
    ])

    print()
    print("=" * 70)
    print(
        f"输入目录: {input_dir}"
    )

    print(
        f"输出目录: {output_dir}"
    )

    print(
        f"图片数量: {len(image_files)}"
    )

    print(
        f"Lab阈值:  {threshold}"
    )

    print("=" * 70)

    # ========================================================
    # 批量处理
    # ========================================================

    results = []

    for i, image_path in enumerate(
        image_files,
        start=1
    ):

        print()
        print(
            f"[{i}/{len(image_files)}]"
        )

        output_path = (
            output_dir
            /
            f"{image_path.stem}.png"
        )

        result = convert_image(
            image_path,
            output_path,
            threshold
        )

        results.append(
            result
        )

    # ========================================================
    # 总体统计
    # ========================================================

    if len(results) == 0:

        print(
            "没有找到图片！"
        )

        return

    total = sum(
        r["total"]
        for r in results
    )

    exact = sum(
        r["exact"]
        for r in results
    )

    approximate = sum(
        r["approximate"]
        for r in results
    )

    unknown = sum(
        r["unknown"]
        for r in results
    )

    print()
    print("=" * 70)
    print("全部处理完成")
    print("=" * 70)

    print(
        f"总像素:       {total:,}"
    )

    print(
        f"精确匹配:     "
        f"{exact:,} "
        f"({exact / total * 100:.4f}%)"
    )

    print(
        f"近似匹配:     "
        f"{approximate:,} "
        f"({approximate / total * 100:.4f}%)"
    )

    print(
        f"未知像素:     "
        f"{unknown:,} "
        f"({unknown / total * 100:.4f}%)"
    )


# ============================================================
# 9. 命令行参数
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "RGB病理组织GT "
            "→ 9类ID Mask"
        )
    )

    parser.add_argument(
        "--input_dir",
        type=str,
        required=True,
        help=(
            "RGB GT图片所在目录"
        )
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help=(
            "输出类别ID Mask目录"
        )
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=10,
        help=(
            "Lab最近颜色匹配阈值，"
            "默认10"
        )
    )

    args = parser.parse_args()

    # ========================================================
    # 调用批量转换函数
    # ========================================================

    batch_convert(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        threshold=args.threshold
    )


# ============================================================
# 10. 程序入口
# ============================================================

if __name__ == "__main__":

    main()