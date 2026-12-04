# 批量切割 HE/IHC tile

`batch_cut_he_ihc.py` 是 `qupath_manual_register.py` 的批量版：

- 读取每张 HE 切片的 15 个中心坐标（单位：微米）
- 每张切片只加载一次 HE dat / IHC dat
- 连续生成 15 个 tile 的 HE/IHC TIFF、GeoJSON、预览和 meta
- 结果输出到 `out/<HE 切片名>/`

## 0. 最简手动版：`cut_patches.py`

不想写 CSV、也不想改脚本时，直接用 `cut_patches.py`：

```bash
cd /media/linjiatai/086399513677BED7/zhang/tool

# 交互式：输入 HE 路径，其余路径可以回车用自动推断值
.venv/bin/python cut_patches.py
```
python cut_patches.py



交互流程：

```text
HE WSI (.svs):        直接把 .svs 拖进终端
HE dat (.dat):        回车（自动找 ../he_dat/<HE名>.dat）
IHC WSI (_warped.tiff): 回车（按 -1/-2/-3/-4 -> C/E/K/P 找，也支持
                       ihc/ 或 ihc_reg/ 下的 *_to_<HE名>.tiff）
IHC dat (.dat):       回车（自动找 ../ihc_dat/<IHC名>[_warped].dat）
输出目录:              回车（默认 <数据目录>/out/<HE名>）
坐标:                  一行一个，支持 13000,5000 或 1.13000,5000
                       粘贴完，最后按一次回车（出现空行）结束
```

如果 IHC 不是自动配对的那张，或者 dat 不在默认目录，在对应提示处
直接输入实际路径即可。

最简一行命令：只给 HE 路径和坐标，其它自动推断：

```bash
.venv/bin/python cut_patches.py \
  --he-wsi /path/2615446-1.svs \
  --coords "1.13000,5000;2.13500,8000;3.19000,8000"
```

需要覆盖自动推断时，再把路径写全：

```bash
.venv/bin/python cut_patches.py \
  --he-wsi  /path/2615446-1.svs \
  --he-dat  /path/2615446-1.dat \
  --ihc-wsi /path/2615446-C_warped.tiff \
  --ihc-dat /path/2615446-C_warped.dat \
  --out     /path/out/2615446-1 \
  --coords "13000,5000;13500,8000;19000,8000"
```

只检查或预览：

```bash
.venv/bin/python cut_patches.py ... --coords "..." --check
.venv/bin/python cut_patches.py ... --coords "..." --dry-run
```

`cut_patches.py` 内部调用 `batch_cut_he_ihc.py`，所以同样会：

- 同一张切片只加载一次 dat
- 自动推断 `_ER/_PR/_HER2/_KI67`
- 一并切出肿瘤 mask（二值 PNG），供 image_view 叠加显示
- 输出新的文件名规范
- 支持断点续跑

切割成功后会自动调用 `ihc_dab_match.py` 做 HE 肿瘤细胞筛选 + IHC DAB
阳性判定（默认参数：`--match-mode he-first`、`--dab-threshold 0.02`、
`--max-dist 20`、`--min-score 0.25`）。`he_geo/`、`ihc_geo/` 里最终
留下的是判定后的 GeoJSON；原始配准 GeoJSON 会先备份到
`<out>/raw_geojson/he_geo/` 和 `<out>/raw_geojson/ihc_geo/`。
续跑时若 GeoJSON 已是判定版则自动跳过，不会把判定结果再次备份。
只有 `image` 布局、输出 IHC tile 且不是 `--ihc-points` 时才判定；
`--check`、`--dry-run`、`--layout flat`、`--no-ihc-tile` 时跳过。

## 1. 数据目录

默认数据根目录：

```text
/media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test
```

目录结构：

```text
test/
  he/         HE .svs
  he_dat/     HE .dat
  ihc/        IHC *_warped.tiff
  ihc_dat/    IHC *_warped.dat
  mask/       与 HE level-0 对齐的肿瘤类别图 <HE名>.tif（可选）
  out/        输出
```

mask 是 uint8 类别图（0 背景 / 1 肿瘤 / 2 间质 / 3 小叶 / 4 坏死），
level-0 尺寸与对应 HE SVS 完全一致。切片时只保留 class 1，输出二值
`0/255` 的 `<stem>_mask.png`（image 布局在 `out/mask/`，flat 布局与 HE tile
同目录）。找不到 mask 时只警告并跳过；加 `--no-mask-tile` 可显式关闭。
CSV 里加 `mask_wsi` 列可指定其它 mask 路径；`cut_patches.py` 交互式运行时
也会单独询问，回车即跳过。

HE 末尾编号与 IHC 字母的配对：

```text
-1 -> C
-2 -> E
-3 -> K
-4 -> P
```

例如：

```text
2615446-1.svs     <-> 2615446-C_warped.tiff
2616167-16-1.svs  <-> 2616167-16C_warped.tiff
2616225-3-1.svs   <-> 2616225-3C_warped.tiff
```

## 2. 常用命令

先进入工具目录：

```bash
cd /media/linjiatai/086399513677BED7/zhang/tool
```

### 2.1 检查文件、配对和坐标

```bash
.venv/bin/python batch_cut_he_ihc.py --check
```

会检查：

- HE SVS / HE dat / IHC TIFF / IHC dat 是否存在
- HE 与 IHC 是否能正确配对
- 15 个坐标是否在切片范围内
- 核心区域是否有一部分超出切片（只警告，脚本会用白底补齐）

### 2.2 打印计划任务

```bash
.venv/bin/python batch_cut_he_ihc.py --dry-run
```

只打印每个 tile 的微米坐标、像素坐标和输出文件名，不裁图。

### 2.3 先跑一张切片验证

```bash
.venv/bin/python batch_cut_he_ihc.py --only 2616225-3-1 --tile 1,2
```

`--only` 支持子串匹配，例如 `--only 2616167-16` 会跑该组 4 张切片。
`--tile` 是坐标表里的序号，从 1 开始。

### 2.4 全量运行

```bash
.venv/bin/python batch_cut_he_ihc.py
```

默认参数与单 tile 示例一致：

```text
--tile-size 1000
--margin 50
--overflow 50
--out-mpp 0.5
--simplify 0.5
QuPath headless 校验开启
```

### 2.5 断点续跑

直接再执行一次：

```bash
.venv/bin/python batch_cut_he_ihc.py
```

已完成的 tile 会跳过；整张切片都完成时不会重新加载 dat。
要强制重跑：

```bash
.venv/bin/python batch_cut_he_ihc.py --force
```

### 2.6 跳过 QuPath 校验（更快）

```bash
.venv/bin/python batch_cut_he_ihc.py --skip-validation
```

注意：跳过校验后，`--skip-validation` 会被写进完成标记；
之后加回校验重跑时，因为参数变了，已完成的 tile 会重新生成。

### 2.7 用 CSV 配置（推荐，不用改代码）

脚本支持把“每张图的路径、patch 数、坐标”全部放在一个 CSV 里。
当前数据已经生成好一份可直接编辑的配置：

```text
/media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test/out/patch_config.csv
```

格式：

```text
slide,index,x_um,y_um,he_wsi,he_dat,ihc_wsi,ihc_dat,out_dir
2615446-1,1,13000,5000,,,,,
2615446-1,2,13500,8000,,,,,
...
2615446-3,15,20500,10200,,,,,
2615446-3,16,26100,5720,,,,,
```

规则：

- **一行 = 一个 patch**；某张切片有多少行，就切多少个 patch。
  增加/删除行即可调整 patch 数。
- `slide`：HE 切片名，例如 `2615446-1`。
- `index`：patch 序号，只用于输出/记录；可省略，省略时自动编号。
- `x_um`、`y_um`：patch 中心坐标，单位微米。
- `he_wsi`、`he_dat`、`ihc_wsi`、`ihc_dat`：
  不填则按 `--data-root` 下的 `he/`、`he_dat/`、`ihc/`、`ihc_dat/`
  自动查找；填了则优先使用。可以写绝对路径，也可以写相对
  `--data-root` 的路径。
- `out_dir`：不填则输出到 `<out-root>/<slide>/`；填了则用指定目录。
- IHC 文件名后缀仍按 `slide` 末尾的 `-1/-2/-3/-4` 自动推断。

用法：

```bash
cd /media/linjiatai/086399513677BED7/zhang/tool

# 先检查配置里的路径和坐标
.venv/bin/python batch_cut_he_ihc.py \
  --config /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test/out/patch_config.csv \
  --check

# 看会切哪些 patch
.venv/bin/python batch_cut_he_ihc.py \
  --config /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test/out/patch_config.csv \
  --dry-run

# 正式运行
.venv/bin/python batch_cut_he_ihc.py \
  --config /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/test/out/patch_config.csv
```

如果只想改某一张图的路径，直接在 `patch_config.csv` 里填对应的
`he_wsi/he_dat/ihc_wsi/ihc_dat`，不用改脚本。

## 3. 输出

每张 HE 切片一个目录：

```text
out/
  2615446-1/
    2615446-1_he_tile_cx49497_cy19037_1000_m50_mpp0.5.tif
    2615446-1_he_tile_cx49497_cy19037_1000_m50_mpp0.5_IHC_tile_ER.tif
    2615446-1_he_tile_cx49497_cy19037_1000_m50_mpp0.5_HE.geojson
    2615446-1_he_tile_cx49497_cy19037_1000_m50_mpp0.5_IHC_ER.geojson
    2615446-1_he_tile_cx49497_cy19037_1000_m50_mpp0.5_ROI.geojson
    2615446-1_he_tile_cx49497_cy19037_1000_m50_mpp0.5_preview.png
    2615446-1_he_tile_cx49497_cy19037_1000_m50_mpp0.5_IHC_tile_ER_preview.png
    2615446-1_he_tile_cx49497_cy19037_1000_m50_mpp0.5_meta.json
  ...
  .batch_state/
    batch.log
    2615446-1/tile_01.json ...
  tile_index.csv
```

命名规则：

```text
HE 文件： <HE切片名>_he_tile_..._<类型>.<ext>
IHC 文件：<HE切片名>_he_tile_..._IHC_<染色>.<ext>
```

染色后缀由 HE 切片名末尾编号决定：

```text
-1 -> _ER
-2 -> _PR
-3 -> _HER2
-4 -> _KI67
```

例如 `2615446-2` 的 IHC tile 是：

```text
2615446-2_he_tile_cx..._IHC_tile_PR.tif
2615446-2_he_tile_cx..._IHC_PR.geojson
```

IHC 文件名里不使用 IHC 自己的名字（如 `2615446-E`），只用对应的 HE 名。

`tile_index.csv` 记录每一行的：

```text
切片名, IHC 名, 序号, 微米坐标, 像素坐标, 输出目录, 文件名前缀, 状态, 耗时
```

`tile_qc.csv` 记录每个 HE tile 的组织占比：

```text
切片名, 文件名前缀, 组织占比, 灰度均值, 灰度标准差, QC
```

组织占比低于 5% 会标成 `LOW_TISSUE`，方便快速找出空白/低组织 tile。

`meta.json` 与 `qupath_manual_register.py` 生成的格式兼容，可以直接配合
`qupath_geojson_back.py` 使用。

## 4. 坐标表

推荐直接用 `--config out/patch_config.csv`，坐标和 patch 数都在 CSV 里改，
不需要动脚本。

不加 `--config` 时，脚本会使用内置的 `COORDS_UM`（单位微米）。
注意：`2616225-3-1` 的第 10 个坐标原表是 `237000,11300`，
237000 um 远超切片范围，脚本按 `23700,11300` 处理，并在代码里写了注释。
如果原意不是 23700，请先修改坐标再重跑该 tile。

当前 `out/2615446-3` 是整理过的 16 个 tile：删除了原来的空白
`#5 (13500,12700)`，并新增了 2 个手工 tile。`out/patch_config.csv`
已经包含这 16 个坐标。内置的 `COORDS_UM["2615446-3"]` 仍保留
原始 15 个坐标，所以直接跑默认模式会把空白 `#5` 重新生成出来；
用 `--config out/patch_config.csv` 就不会。

## 5. 速度说明

逐条调用 `qupath_manual_register.py` 时，每个 tile 都会重新加载
几百 MB 的 `.dat`。本脚本对同一张切片只加载一次 HE/IHC dat，
然后连续切 15 个 tile，因此总耗时主要花在：

- 每张切片的 dat 加载（约 1–3 分钟，取决于 dat 大小）
- 每个 tile 的裁图、GeoJSON 生成、TIFF 写入（约 3–8 秒）
- QuPath 校验（每个 tile 一次进程，约 1–3 秒）

若不想等待校验，使用 `--skip-validation`。

## 6. 依赖

使用工具目录下的 `.venv`：

```bash
.venv/bin/python batch_cut_he_ihc.py --check
```

依赖：`openslide-python`、`tifffile`、`zarr`、`opencv-python`、
`shapely`、`joblib`、`numpy`。

QuPath 默认路径：

```text
/home/linjiatai/QuPath/QuPath/bin/QuPath
```

可用 `--qupath-bin` 覆盖。
