# QuPath 手动拖动配准：HE/IHC tile + GeoJSON

## 0. 一句话

从 HE `.svs` 裁一个以指定位置为中心的 tile，同时裁同一位置的 IHC tile，
导出可拖进 QuPath 的 HE/IHC GeoJSON；在 QuPath 里手动拖动 IHC 标注，
再导出新位置，最后用 `qupath_geojson_back.py` 加回整张坐标。

---

## 1. 文件

| 文件 | 作用 |
|---|---|
| `qupath_manual_register.py` | 裁 HE/IHC tile，生成 HE/IHC GeoJSON、ROI、预览、meta |
| `qupath_geojson_back.py` | 把 QuPath 在 tile 上导出的 GeoJSON 加回裁图原点 |
| `README_qupath_manual_register.md` | 本说明 |

依赖：`openslide`、`tifffile`、`zarr`、`opencv-python`、`shapely`、`joblib`、`numpy`。
QuPath 建议 0.4 以上；本机已验证 **QuPath 0.7.0**。

---

## 2. 快速开始

### 2.1 找中心坐标：QuPath 显示的是像素还是微米？

QuPath 的 `View → Show cursor location` 有两种显示方式，由这个偏好控制：

```text
Edit → Preferences… → Use calibrated location text
```

- **勾选**：显示校准单位，通常是 **µm**（你当前看到的就是这种）
- **取消勾选**：显示 **level-0 像素**

本脚本的 `--center-x/--center-y` 默认单位是 **HE level-0 像素**。
如果 QuPath 显示的是 µm，有两种做法：

**做法 A（推荐）：让脚本直接吃 µm**

加 `--center-unit um`，直接把 QuPath 里的 µm 数值填进去：

```bash
--center-x 14445.2 --center-y 11818.8 --center-unit um
```

脚本会用 HE SVS 的 mpp 自动换算：

```text
x_px = x_um / mpp
y_px = y_um / mpp
```

HE 的 mpp 是 `0.26264`，所以：

```text
1 px   = 0.26264 µm
100 µm = 380.75 px
1 mm   = 3807.5 px
55000 px = 14445.2 µm
```

**做法 B：让 QuPath 显示像素**

`Edit → Preferences…` 取消勾选 `Use calibrated location text`，
重新看 cursor location，显示的 x/y 就是像素，直接填
`--center-x/--center-y`（不加 `--center-unit`）。

> 注意：QuPath 的 µm 坐标也是以图像左上角为原点，和像素坐标是线性比例关系；
> 只要 pixel size 校准正确，两种方式等价。不要混用：显示 µm 就加
> `--center-unit um`，显示 px 就不加。

Shift+F 填充

### 2.2 生成 tile + GeoJSON

```bash
python qupath_manual_register.py \
  --he_wsi  /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test3/he/2616167-16-2.svs \
  --he_dat   /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test3/he_dat/2616167-16-2.dat \
  --ihc_wsi  /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test3/ihc/2616167-16E_warped_2nl.tiff \
  --ihc_dat  /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test3/ihc_dat/2616167-16E_warped_2nl.dat \
  --out      /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test3/out \
  --center-x 5700  --center-y 2800  --center-unit um\
  --tile-size 1000 --margin 50 --overflow 50 \
  --out-mpp 0.5 \
  --simplify 0.5 --validate 
```


2616167-16-2

5700 2800

5300 3100

5400 4100

6100 4300

4400 9400

21600 14600

21000 15900

14800 7200

13300 5100

11400 5100



2616167-16-4

12000 2800

28000 3700

8200 8000

8200 9100

11600 15700

11100 17500

25000 17300

21500 16700

18000 5700

17100 14300

18400 15800

















21000 5300

18400 11200

27000 6900

24300 5760

31200 5200

19600 13700

20500 16200

15700 17400

16600 17600

25300 12100


222222222222222

4300 9200

4500 9500

5600 10100

15800 6800

12600 9500

17400 16500

21100 12600

18400 10000

17700 7600

13400 6000



3333333333333333333333333

8600 6900

7630 5960

10000 7080

12600 4300

15500 14600

23000 12500

20500 12800

15800 13400

14500 17700

5400 13200

如果 QuPath 显示的是 µm，把 `--center-x/--center-y` 换成 µm 值，并加
`--center-unit um`；如果显示的是像素，就保持默认 `--center-unit px`（可省略）。

如果 HE/IHC 的 mpp 标签不一致（例如 HE 40x、IHC 20x），加：

```bash
--out-mpp 0.5
```

让两张 tile 一起输出为 20x、同尺寸、同 mpp。详见 2.5 节。

### 2.3 输出

假设 `--center-x 55000 --center-y 45000 --tile-size 5000 --margin 500`：

```text
manual_reg_out/
  he_tile_cx55000_cy45000_5000_m500.tif
  he_tile_cx55000_cy45000_5000_m500_IHC_tile.tif

  he_tile_cx55000_cy45000_5000_m500_preview.png
  he_tile_cx55000_cy45000_5000_m500_IHC_tile_preview.png

  he_tile_cx55000_cy45000_5000_m500_HE.geojson
  he_tile_cx55000_cy45000_5000_m500_IHC.geojson
  he_tile_cx55000_cy45000_5000_m500_ROI.geojson
  he_tile_cx55000_cy45000_5000_m500_meta.json
```

| 文件 | 说明 |
|---|---|
| `..._...tif` | HE 6000×6000 pyramid TIFF，QuPath 直接打开 |
| `..._IHC_tile.tif` | IHC 同一位置、同一画布的 pyramid TIFF |
| `..._preview.png` | HE 底，HE 红 0.4 + IHC 绿 0.4 |
| `..._IHC_tile_preview.png` | IHC 底，IHC 绿 0.4 |
| `..._HE.geojson` | HE 标注，分类名 `HE`，红色 |
| `..._IHC.geojson` | IHC 标注，分类名 `IHC`，绿色 |
| `..._ROI.geojson` | 黄色矩形，标出中间 5000×5000 核心区域 |
| `..._meta.json` | 裁图原点、尺寸、缩放、IHC tile 路径等 |

如果加了 `--out-mpp 0.5`，文件名会多一个后缀：

```text
he_tile_cx..._m500_mpp0.5.tif
he_tile_cx..._m500_mpp0.5_IHC_tile.tif
...
```

### 2.4 尺寸说明

`--tile-size 5000 --margin 500` 的输出画布是：

```text
6000 × 6000
┌────────────────────────┐
│ 500 px 冗余            │
│   ┌────────────────┐   │
│   │ 5000 × 5000    │   │
│   │ 核心区域       │   │
│   └────────────────┘   │
│ 500 px 冗余            │
└────────────────────────┘
```

- 真正保证“拖动时四周还有标注/组织”的是 `--margin`。
- `--overflow` 是额外保留到画布外的 GeoJSON 对象；图像外的那部分 QuPath 可能看不到。
- 如果要**严格 5000×5000 文件**，用 `--margin 0`，但就没有四周冗余了。
- 预计拖动超过 500 px，就把 `--margin` 加到 1000 或 2000。

### 2.5 HE/IHC mpp 不一致（例如 HE 40x、IHC 20x）

如果配准后两张图 **像素尺寸相同、但 mpp 标签不同**：

```text
HE  : 128440×89662, mpp=0.26264  (40x)
IHC : 128440×89662, mpp=0.5      (20x)
```

**如果配准输出确实是像素一一对应的**，说明 IHC 配准图已经被重采样到 HE 的像素网格，
两个数组的**同一个像素索引对应同一个位置**；IHC 文件里的 `0.5` 是原始 20x 的旧元数据，
不代表配准后数组的真实 mpp。可以用一张有清晰结构的 tile 叠一下确认像素是否真的对齐。

这种情况下：

- **不要**分别用 HE 的 0.26264 和 IHC 的 0.5 去算 µm 坐标再裁图，否则两张图会裁到不同位置。
- **正确做法**：用同一套像素 `(x0, y0, w, h)` 同时裁 HE 和 IHC。
- 本脚本就是这么做的：IHC tile 和 HE tile 使用同一个 `canvas_x0/canvas_y0`，且两张 tile 写同一个 mpp。

如果希望输出 **20x（0.5 mpp）**：

```bash
--out-mpp 0.5
```

脚本会把 HE tile 和 IHC tile **一起**重采样到 0.5 mpp，输出同样尺寸、同样 mpp；
GeoJSON 坐标也同步缩放，所以还能直接叠在 tile 上。

例：

```bash
python qupath_manual_register.py \
  --he_wsi  /path/HE.svs \
  --he_dat  /path/HE.dat \
  --ihc_wsi /path/IHC_warped.ome.tiff \
  --ihc_dat /path/IHC_warped.dat \
  --out     /path/manual_reg_20x \
  --center-x 50000 --center-y 38000 \
  --tile-size 5000 --margin 500 --overflow 500 \
  --out-mpp 0.5 \
  --simplify 0.5 --validate
```

输出：

```text
HE  tile : 6000×6000, mpp=0.5
IHC tile : 6000×6000, mpp=0.5
核心    : 中间 5000×5000，mpp=0.5
```

注意：`--tile-size`/`--margin` 是**输出像素**。`--out-mpp 0.5` 时，
脚本会从 HE 40x 原图裁 `6000 / (0.26264/0.5) ≈ 11422` 像素，
再和 IHC 一起缩放到 6000×6000 输出，所以核心仍然是 5000×5000（20x 像素）。

`--out-mpp` 不填时，两张 tile 都沿用 HE 的 mpp（40x 时为 0.26264），
同样保证 HE/IHC 位置和 mpp 一致。

---

## 3. `qupath_manual_register.py` 全部参数

| 参数 | 必填 | 默认 | 说明 |
|---|---|---|---|
| `--he_wsi` | ✔ | - | HE 原图 `.svs` |
| `--he_dat` | ✔ | - | HE dat 文件 |
| `--ihc_wsi` | ✔ | - | IHC 配准图 `.ome.tiff` / `.tiff` |
| `--ihc_dat` | ✔ | - | IHC dat；也可以是 `*_pos.dat` |
| `--out` | ✔ | - | 输出目录 |
| `--center-x` | | 图像中心 | tile 中心 x；单位由 `--center-unit` 决定 |
| `--center-y` | | 图像中心 | tile 中心 y；单位由 `--center-unit` 决定 |
| `--center-unit` | | `px` | `px`=HE level-0 像素；`um`=微米 |
| `--tile-size` | | `5000` | 核心 tile 边长（**输出像素**） |
| `--out-mpp` | | HE 的 mpp | 输出 tile 的 mpp；`0.5` = 20x，HE/IHC 会一起重采样到同一 mpp |
| `--margin` | | `500` | 四周冗余（**输出像素**）；输出画布 = tile + 2×margin |
| `--overflow` | | `500` | GeoJSON 额外保留到画布外的输出像素 |
| `--simplify` | | `0.5` | 轮廓简化容差（level-0 像素）；`0` = 不简化 |
| `--ihc-points` | | 关 | IHC 导出点而不是多边形（QuPath 更轻） |
| `--he-fill-alpha` | | `0.4` | 预览图 HE 填充 alpha（不透明度） |
| `--ihc-fill-alpha` | | `0.4` | 预览图 IHC 填充 alpha（不透明度） |
| `--no-preview` | | 关 | 不生成预览 PNG |
| `--no-ihc-tile` | | 关 | 不输出 IHC 同一位置的 tile（默认输出） |
| `--validate` | | 关 | 用 QuPath headless 校验 GeoJSON |
| `--qupath-bin` | | `/home/linjiatai/QuPath/QuPath/bin/QuPath` | QuPath 可执行文件 |

### 3.1 `--simplify` 怎么选

- `0.5`：默认，轮廓约保留到 0.5 像素精度，适合 0.26–0.5 mpp。
- `0`：不简化，文件最大、QuPath 最慢。
- `1.0`：更轻，QuPath 拖动更流畅，边界略粗。
- 如果 QuPath 打开很慢，优先 `--simplify 1.0`；仍慢就 `--ihc-points`。

### 3.2 `--ihc-points`

IHC 标注改成点，GeoJSON 很小、QuPath 很快，适合只做整体平移；
缺点是看不到细胞核轮廓，边界对齐不如多边形直观。

### 3.3 `--validate`

会调用：

```text
/home/linjiatai/QuPath/QuPath/bin/QuPath script ...
```

逐个 feature 用 `GsonTools.fromJson` 解析，输出：

```text
QP_VALIDATE ... total=... ok=... bad=0
```

`bad=0` 才说明 QuPath 能完整导入。脚本内部已经用 Shapely 修复：

- 自交多边形
- 180° 回折尖刺
- 坐标 round 后产生的无效多边形

所以正常情况下不需要手工清理 GeoJSON。

---

## 4. 坐标和缩放规则

### 4.1 GeoJSON 坐标

- GeoJSON 坐标是 **tile 画布局部像素**，原点在画布左上角。
- 整张 HE 坐标 = tile 坐标 + `(canvas_x0, canvas_y0)`。
- `meta.json` 里保存了：

```json
{
  "canvas_x0": 52000,
  "canvas_y0": 42000,
  "canvas_w": 6000,
  "canvas_h": 6000,
  "core_x0": 52500,
  "core_y0": 42500,
  "core_w": 5000,
  "core_h": 5000
}
```

### 4.2 dat 到 tile 的缩放

脚本按 dat 的元数据换算：

```text
IHC proc 坐标
  → IHC base 坐标（base_dimensions / proc_dimensions）
  → HE base 坐标（HE base / IHC base）
  → 减去 canvas_x0/y0
```

正常配准图与 HE base 尺寸相同，比例是 `1.9037` 左右（proc 0.5 mpp → base 0.26264 mpp）。

### 4.3 IHC tile

- 如果 IHC 配准图 base 尺寸和 HE 相同：直接 1:1 裁剪。
- 如果不同：按比例裁对应区域，再 resize 到 HE canvas，保证两张 tile 像素对齐。
- IHC tile 的 pixel size 写成 HE 的 mpp，QuPath 里两张图坐标一致。

---

## 5. QuPath 里的操作

### 5.1 打开 tile

直接拖 `he_tile_...tif` 进 QuPath，或 `File → Open`。
IHC tile 可以单独打开做对照：

```text
he_tile_..._IHC_tile.tif
```

两张 tile 的坐标和尺寸都一样。

### 5.2 导入 GeoJSON

两种方式：

- 直接把 `..._HE.geojson`、`..._IHC.geojson` 拖进窗口（QuPath 0.4+）
- 或 `File → Object data… → Import objects`

先导入 HE，再导入 IHC。

### 5.3 设置透明度

把 QuPath 顶部的 **annotation opacity** 调到 **0.4**。
`Shift+F` 切换填充/不填充。

> QuPath 的 annotation 透明度是**全局**的，不能直接给 HE 0.5、IHC 0.2 这种按分类不同的 alpha。
> HE/IHC 都要 0.4 时，这个全局值正好。
>
> 脚本里的 `--he-fill-alpha/--ihc-fill-alpha` **只影响生成的预览 PNG**，
> 不会写进 GeoJSON；QuPath 里的透明度仍由它自己的 opacity 滑块控制。

### 5.4 锁定 HE，避免误拖

1. `Objects → Select… → Select objects by classification` → `HE`
2. `Objects → Lock… → Lock selected objects`（`Shift+Ctrl+K`）

### 5.5 选中 IHC

`Objects → Select… → Select objects by classification` → `IHC`

或者：

```text
Alt+Ctrl+A          全选
再按分类只保留 IHC
```

### 5.6 平移

- 按 `M` 切到 Move 工具
- 点住任意一个已选中的 IHC 标注拖动
- 所有选中的 IHC 会一起平移
- 要精确输入 dx/dy：`Objects → Annotations… → Transform annotations`（`Shift+Ctrl+T`）

> 如果拖动的是整个 viewer 而不是标注，说明没有选中 IHC；先按 `Esc`，再按分类重新选。

### 5.7 导出新位置

1. 保持 IHC 选中
2. `File → Object data… → Export as GeoJSON`
3. 导出对话框选 **Selected objects**，不要选 All objects

导出的 GeoJSON 坐标是 tile 局部坐标，下一步要加回原点。

---

## 6. 导出后还原整张坐标

```bash
python qupath_geojson_back.py \
  --geojson /path/manual_reg_out/QuPath_export_IHC.geojson \
  --meta    /path/manual_reg_out/he_tile_cx55000_cy45000_5000_m500_meta.json \
  --out     /path/manual_reg_out/IHC_moved_full.geojson
```

输出是整张 HE level-0 坐标，可以直接拖到整张 HE SVS 上检查。

### `qupath_geojson_back.py` 参数

| 参数 | 必填 | 默认 | 说明 |
|---|---|---|---|
| `--geojson` | ✔ | - | QuPath 导出的 tile GeoJSON |
| `--meta` | | - | `qupath_manual_register.py` 生成的 `*_meta.json` |
| `--canvas-x0` | | - | 不用 meta 时手动给画布左上角 x |
| `--canvas-y0` | | - | 不用 meta 时手动给画布左上角 y |
| `--tile-scale` | | meta 的 `out_scale` | tile 像素 → 基准层像素比例；`--out-mpp 0.5` 时自动为 0.52528 |
| `--dx` | | `0` | 额外平移 x |
| `--dy` | | `0` | 额外平移 y |
| `--out` | ✔ | - | 输出整张坐标 GeoJSON |

`--meta` 和 `--canvas-x0/--canvas-y0` 二选一。

---

## 7. 实际测试数据和结果

### 7.1 小数据：2616225-3-1 + 2616225-3C

```bash
python qupath_manual_register.py \
  --he_wsi  /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test/he/2616225-3-1.svs \
  --he_dat  /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test/he_dat/2616225-3-1.dat \
  --ihc_wsi /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test/ihc/2616225-3C_warped.tiff \
  --ihc_dat /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test/ihc_dat/2616225-3C_warped.dat \
  --out /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test/manual_reg_2616225-3-1_C \
  --center-x 50000 --center-y 38000 \
  --tile-size 5000 --margin 500 --overflow 500 \
  --simplify 0.5 --validate
```

结果：

```text
HE  tile : 6000×6000，4 层 pyramid
IHC tile : 6000×6000，4 层 pyramid
HE  GeoJSON : 1386 / 1386 通过
IHC GeoJSON : 2302 / 2302 通过
```

### 7.2 2617860 大图

```bash
python qupath_manual_register.py \
  --he_wsi  /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/reg_he/2617860-2.svs \
  --he_dat  /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/cellpose_he/2617860-2.dat \
  --ihc_wsi /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/reg_ihc/2617860-E_warped.tiff \
  --ihc_dat /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/cellpose_ihc/2617860-E_warped.dat \
  --out /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/manual_reg_2617860_E \
  --center-x 55000 --center-y 45000 \
  --tile-size 5000 --margin 500 --overflow 500 \
  --simplify 0.5 --validate
```

结果：

```text
HE  GeoJSON : 9239 / 9239 通过
IHC GeoJSON : 14461 / 14461 通过
tile        : 6000×6000，4 层 pyramid
耗时        : 295.7 s
```

已测试输出副本：

```text
/media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test/manual_reg_2617860_E/
```

### 7.3 20x 一致性测试

用 `--out-mpp 0.5` 重新切小数据：

```bash
python qupath_manual_register.py \
  --he_wsi  .../test/he/2616225-3-1.svs \
  --he_dat  .../test/he_dat/2616225-3-1.dat \
  --ihc_wsi .../test/ihc/2616225-3C_warped.tiff \
  --ihc_dat .../test/ihc_dat/2616225-3C_warped.dat \
  --out     .../test/manual_reg_20x_6000 \
  --center-x 50000 --center-y 38000 \
  --tile-size 5000 --margin 500 --overflow 500 \
  --out-mpp 0.5 --simplify 0.5 --validate
```

结果：

```text
HE  tile : 6000×6000, mpp=0.5
IHC tile : 6000×6000, mpp=0.5
HE  GeoJSON : 4032 / 4032 通过
IHC GeoJSON : 6811 / 6811 通过
```

QuPath 0.7.0 实测两张 tile 都读成 `0.5 µm/px`，尺寸完全一致。

### 7.4 QuPath 往返测试

用 QuPath headless 模拟：

- 导入 1386 HE + 2302 IHC
- 把 IHC 整体平移 `(25, 10)`
- 导出 2302 IHC
- 质心位移正好 `(25, 10)`
- 用 `qupath_geojson_back.py` 加回原点，坐标验证正确

说明「导入 → 拖动 → 导出 → 还原」链路可用。

---

## 8. 常见问题

### Q1. `QP_VALIDATE ... bad > 0`

说明 QuPath 解析失败。当前版本已经内置 Shapely 修复：

- 自交
- 回折尖刺
- round 后的无效多边形

如果还遇到：

1. 加 `--simplify 1.0` 重跑
2. 或加 `--ihc-points` 只用点
3. 把出错的那个 GeoJSON 发我，我看具体 feature

### Q2. QuPath 打开/拖动很慢

- 用 `--simplify 1.0`
- 或 `--ihc-points`
- 或把 `--tile-size` 改成 3000、`--margin` 改成 300

### Q3. GeoJSON 整体偏移

检查：

- 是否用的同一个 tile 和同一个 `meta.json`
- 是否把整张坐标的 GeoJSON 导进了 tile
- 是否手动改过 `canvas_x0/y0`

### Q4. IHC tile 有黑边/白边

IHC 配准图本身可能有黑边（moving 没盖满 fixed 视野）或白边（越界填充）。
这是原图内容，不是脚本错位。

### Q5. 我要严格 5000×5000，不要 6000

```bash
--margin 0
```

但这样拖动时四周没有冗余，不建议。

### Q6. 输出为什么不是 `.svs`

Aperio SVS 是私有格式，Python 不直接写。脚本输出的是：

- QuPath 可直接打开
- 带 pyramid
- 带正确 mpp

的 TIFF。若下游强制要 `.svs`，需要再用 QuPath/`bftools`/`vips` 转换。

### Q7. QuPath 里怎么只显示 IHC

- `Objects → Select… → Select objects by classification` → `IHC`
- 或者在分类显示里把 HE 的透明度/颜色调淡
- 也可以先锁定 HE，避免误拖

---

## 9. 更好的方法和局限

### 9.1 更适合大位移/旋转/缩放

手动拖 annotation 本质是**刚体平移**，适合修正十几到几十像素的残差。
如果有明显旋转、尺度差或局部非线性形变：

1. **Landmark + 仿射**：选 3–6 对对应点，`cv2.estimateAffinePartial2D` / `estimateAffine2D`，再作用到全部 IHC 标注。
2. **Landmark + TPS**：对应点多于 6 个且局部形变明显时，用 thin-plate spline 做非刚性校正。
3. **QuPath Interactive image alignment**（`Analyze → Interactive image alignment`，实验性）可以做 affine 交互对齐，但对 WSI 支持有限。
4. 只是整体平移 → 当前 tile + GeoJSON 手动拖最简单。

### 9.2 当前方案不足

- **只做平移**：旋转要用 `Transform annotations` 或 landmark 仿射。
- **QuPath 透明度全局**：不能按分类分别设 alpha；HE/IHC 都 0.4 没问题。
- **标注多时慢**：用 `--simplify` 或 `--ihc-points`。
- **tile 边界**：`margin` 有限；拖太远会没标注。
- **输出是 TIFF 不是 SVS**。
- **HE/IHC dat 必须在同一坐标网格**：脚本按 `proc_dimensions`/`base_dimensions` 换算；如果 IHC 配准不是输出到 HE 网格，需要先确认配准输出。

---

## 10. 推荐操作顺序

1. 用 `--center-x/--center-y` 选组织丰富、结构清晰的区域。
2. 生成 HE tile + IHC tile + 两个 GeoJSON。
3. QuPath 打开 HE tile，透明度 0.4，导入 HE/IHC GeoJSON。
4. 锁 HE，按分类选 IHC。
5. `M` 拖动，或 `Shift+Ctrl+T` 精确平移。
6. 导出 **Selected objects** 的 IHC GeoJSON。
7. `qupath_geojson_back.py` 加回整张坐标。
8. 在整张 HE SVS 上再导入一次，检查另一块区域是否也对齐。
9. 如果只有局部对齐，说明需要仿射/TPS，不要用单一平移硬套。
