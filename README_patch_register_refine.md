# HE/IHC patch 级配准细化

`patch_register_refine.py` 用于在 wsireg 全片配准之后，对每个
1000×1000 patch 再做一次局部细化，并按 `image_all` 的命名规范输出
HE / IHC / GeoJSON。

支持：

- `--method sift`：SIFT + FLANN + Lowe ratio + RANSAC 仿射
- `--method ecc`：ECC 平移/欧氏/仿射
- `--method auto`：先试 SIFT，失败或不满足先验时自动回退 ECC

> 重要：HE 和 IHC 是不同染色，通常是连续切片。raw RGB 上的 SIFT
> 描述子经常找不到可靠对应点。**在这批 2615446-3 数据上，SIFT
> 的 RANSAC 内点只有 2–3 个，10 个 patch 全部不可用。** 因此默认
> 推荐 `--method auto` 或 `--method ecc`，SIFT 只作为可选分支。

---

## 1. 为什么 SIFT 在 HE/IHC 上容易失败

SIFT 匹配的是局部梯度纹理。HE 里是苏木素/伊红染色的细胞核和胞质，
IHC 里是 DAB 阳性信号 + 苏木素复染，同一位置的像素梯度方向、强弱
都可能不同；再加上连续切片本身有轻微形变，所以：

- 关键点很多（几千个），但 Lowe ratio 后只剩几十对；
- RANSAC 往往只有 2–4 个内点，估计出的变换是随机的；
- 强行接受会把 IHC 拉到错误位置。

我在这批 patch 上实测（`--method sift --prep clahe`）：

```text
10/10 rejected，SIFT inliers = 2~3，远低于 15
```

所以不要用 raw RGB SIFT 直接做 HE/IHC patch 配准。

---

## 2. 推荐流程

1. 以 wsireg 的非刚性结果为初值，**不要从零开始配准**。
2. patch 级只做小范围残差修正：
   - 平移：`--ecc-motion translation`（推荐，最稳）
   - 旋转：`--ecc-motion euclidean`（更激进，需要更严格 QC）
   - 仿射：`--ecc-motion affine`（一般不需要）
3. 用 NCC 做 QC：只接受“配准后 NCC 比配准前高”的 patch。
4. 不接受低纹理/脂肪为主的 patch；这些 patch 保持原状，避免越配越差。
5. 如果全局 ECC 后还有平滑的局部错位，脚本默认会再做一次
   **局部非刚性细化**（grid ECC + 平滑位移场）。只有局部 NCC 比全局
   NCC 更高时才采用；否则自动回退到全局 ECC。可用 `--no-ecc-local` 关闭。

---

## 3. 输出命名规范（对齐 `image_all`）

脚本默认 `--layout image_all`，输出：

```text
<out-dir>/
  he_all/        <prefix>_he_tile_..._mpp0.5.tif
  he_geo_all/    <prefix>_he_tile_..._mpp0.5_HE.geojson
  ihc_all/       <prefix>_he_tile_..._mpp0.5_IHC_tile_<marker>.tif
  ihc_geo_all/   <prefix>_he_tile_..._mpp0.5_IHC_<marker>.geojson
  qc/            <prefix>_he_tile_..._mpp0.5_qc.png
  transforms.csv
  report.json
```

规则：

- `<prefix>` 是 HE 图像名前缀，例如 `2615446-1`、`2616167-16-3`；
- 输出 HE 文件始终带 `<prefix>_`；
- 输出 IHC 文件也用 **HE 的前缀**，不使用 IHC 自己的切片名；
- 输入文件名末尾的 `_norigid` / `_nonrigid` / `_rigid` 会在输出名中去掉；
- IHC 的 `<marker>` 按 `<prefix>` 最后一个 `-1/-2/-3/-4` 推断：

```text
-1 -> HER2
-2 -> ER
-3 -> KI67
-4 -> PR
```

例如：

```text
输入 HE : 2615446-1_he_tile_cx44548_cy66250_1000_m50_mpp0.5_norigid.tif
输出 HE : 2615446-1_he_tile_cx44548_cy66250_1000_m50_mpp0.5.tif

输入 IHC: 2615446-1_he_tile_cx44548_cy66250_1000_m50_mpp0.5_IHC_tile_HER2_norigid.tif
输出 IHC: 2615446-1_he_tile_cx44548_cy66250_1000_m50_mpp0.5_IHC_tile_HER2.tif

输出 HE geo : 2615446-1_he_tile_cx44548_cy66250_1000_m50_mpp0.5_HE.geojson
输出 IHC geo: 2615446-1_he_tile_cx44548_cy66250_1000_m50_mpp0.5_IHC_HER2.geojson
```

> rejected 的 patch 也会输出。IHC 图像使用原图（identity），
> IHC GeoJSON 使用原坐标；`transforms.csv` 里会写 `status=rejected`，
> 并给出拒绝原因。这样输出目录是一套完整数据，不会缺 tile。

---

## 4. 快速开始

### 4.1 先看配对

```bash
cd /media/linjiatai/086399513677BED7/zhang/tool

.venv/bin/python patch_register_refine.py \
  --he-dir  /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/he \
  --ihc-dir /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/ihc \
  --tag auto --stain KI67 \
  --out-dir /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/out \
  --dry-run
```

如果你的目录里是 `_norigid`，但命令里写成了 `--tag rigid`，脚本会
先警告，然后自动按文件名里的实际 tag 重新配对。也可以直接写：

```bash
--tag auto
# 或
--tag norigid
```

### 4.2 推荐：自动模式（SIFT 失败则 ECC）

```bash
.venv/bin/python patch_register_refine.py \
  --he-dir  /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/he \
  --ihc-dir /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/ihc \
  --tag auto --stain KI67 \
  --out-dir /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/out \
  --method auto --save-warped
```



如果 GeoJSON 在旁边的 `he_geo` / `ihc_geo`，脚本会自动查找；
也可以显式指定：

```bash
  --he-geo-dir  .../patch_refine_auto/he_geo \
  --ihc-geo-dir .../patch_refine_auto/ihc_geo
```

默认参数已经偏向“稳”：

```text
--layout image_all
--work-scale 0.5
--ecc-motion translation
--ecc-blur-sigma 10
--min-ecc-cc 0.20
--max-shift 120
--min-ncc-gain 0
--ecc-local 默认开启
--local-min-gain 0.005
```

如果不想做局部非刚性，加 `--no-ecc-local`。

在这批 `patch_refine_auto` 的 20 个 patch 上，默认 `auto` 的结果是：

```text
accepted = 14
rejected = 6

其中：
  ecc+local  = 9   # 局部非刚性有提升
  ecc        = 5   # 全局 ECC 已经够好，局部细化没有通过 QC
  identity   = 6   # 拒绝，保持原图
```

局部细化不是每个 patch 都有用；它只会在 `local_ncc_gain > 0` 且
超过 `--local-min-gain` 时才采用，否则自动回退。

cd /media/linjiatai/086399513677BED7/zhang/tool

.venv/bin/python patch_register_refine.py \
  --he-dir  /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/he \
  --ihc-dir /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/ihc \
  --tag auto --stain KI67 \
  --out-dir /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/out \
  --method auto --save-warped \
  --he-geo-dir  /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/he_geo \
  --ihc-geo-dir /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/ihc_geo

cd /media/linjiatai/086399513677BED7/zhang/tool

.venv/bin/python patch_register_refine.py \
  --he-dir  /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/he \
  --ihc-dir /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/ihc \
  --tag auto --stain KI67 \
  --out-dir /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/out_ecc \
  --method auto --save-warped \
  --he-geo-dir  /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/he_geo \
  --ihc-geo-dir /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/ihc_geo

### 4.3 只跑 SIFT（用于确认 SIFT 是否可用）

```bash
.venv/bin/python patch_register_refine.py \
  --he-dir  /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/he \
  --ihc-dir /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/ihc \
  --tag auto --stain KI67 \
  --out-dir /media/linjiatai/086399513677BED7/zhang/dataset/20260924_gd_he_ihc/contrast/image/patch_refine_auto/out_sift \
  --method sift --prep clahe --work-scale 0.5
```

### 4.4 只跑 ECC

```bash
.venv/bin/python patch_register_refine.py \
  --he-dir  .../image/he \
  --ihc-dir .../image/ihc \
  --tag auto --stain KI67 \
  --out-dir /tmp/patch_refine_ecc \
  --method ecc --ecc-motion translation
```

### 4.5 需要旋转时

```bash
--method ecc --ecc-motion euclidean
```

注意：`euclidean` 更容易在低纹理 patch 上过拟合。建议同时加严：

```bash
--max-shift 80 --max-rot 5 --min-ncc-gain 0.02
```

---

## 5. 输出说明

```text
out/
  he_all/            HE 图像（复制，统一命名）
  he_geo_all/        HE GeoJSON（复制，统一命名）
  ihc_all/           配准后的 IHC 图像（rejected 时为原图）
  ihc_geo_all/       配准后的 IHC GeoJSON（rejected 时为原坐标）
  qc/
    *_qc.png          5 联图：HE / IHC before / overlay before /
                      IHC warped / overlay warped
  field/              （--save-field）局部非刚性位移场 npz
  transforms.csv      每个 patch 的变换矩阵、平移/旋转/缩放、NCC、状态
  report.json         汇总
  matches/            （--save-matches）SIFT 匹配图
```

`method` 可能是：

```text
ecc         全局 ECC，局部非刚性没有通过 QC
ecc+local   全局 ECC + 局部非刚性
sift        SIFT（很少见）
identity    拒绝，保持原图
```

`transforms.csv` 里和局部非刚性相关的列：

```text
local_used        是否采用局部细化
local_blocks      参与拟合的局部块数量
local_cc_med      局部块 ECC cc 中位数
local_cc_min      局部块 ECC cc 最小值
local_max_shift   位移场最大平移（原图像素）
local_ncc_before  全局 ECC 后的 NCC
local_ncc_after   局部细化后的 NCC
local_ncc_gain    局部细化相对全局的 NCC 提升
field_file        位移场 npz 路径
```

如果想让目录名不带 `_all`，加：

```bash
--layout flat
```

此时输出到 `he/`、`he_geo/`、`ihc/`、`ihc_geo/`。

`transforms.csv` 里的 `M00..M12` 是 **IHC -> HE** 的 2×3 仿射矩阵：

```text
x_he = M00 * x_ihc + M01 * y_ihc + M02
y_he = M10 * x_ihc + M11 * y_ihc + M12
```

如果你要把 IHC 的 GeoJSON 坐标对到 HE：

```python
import numpy as np

M = np.array([[M00, M01, M02],
              [M10, M11, M12]])

xy_he = xy_ihc @ M[:, :2].T + M[:, 2]
```

脚本已经内置了 GeoJSON 变换；只有 `status=accepted` 的 patch 会应用
矩阵，rejected 的 patch 只是复制原文件。

---

## 6. 参数说明

### 6.1 配对 / 命名

| 参数 | 说明 |
|---|---|
| `--he-dir` / `--ihc-dir` | HE/IHC patch 目录 |
| `--he-glob` | HE 文件 glob，默认 `*.tif` |
| `--tag` | 文件名后缀，如 `rigid`、`norigid`；默认 `auto` 自动识别 |
| `--stain` | IHC 染色名，默认 `KI67`；当前缀能推断 marker 时会被覆盖 |
| `--prefix` | HE 文件名不含切片前缀时，手工指定，如 `2615446-1` |
| `--marker` | 强制 IHC 后缀，如 `HER2` / `ER` / `KI67` / `PR` |
| `--layout` | `image_all`（默认）或 `flat` |
| `--manifest` | 可选 CSV（两列 `he,ihc`），手工指定配对 |

默认配对规则：

```text
HE : <prefix>_he_tile_cx..._cy..._1000_m50_mpp0.5_<tag>.tif
IHC: <prefix>_he_tile_cx..._cy..._1000_m50_mpp0.5_IHC_tile_<marker>_<tag>.tif
```

也兼容没有 `<tag>` 的 `image_all` 命名。

### 6.2 方法

| 参数 | 说明 |
|---|---|
| `--method auto` | 先 SIFT，失败回退 ECC（推荐） |
| `--method sift` | 只 SIFT |
| `--method ecc` | 只 ECC |
| `--ecc-motion translation` | 只估平移（推荐） |
| `--ecc-motion euclidean` | 平移 + 旋转 |
| `--ecc-motion affine` | 平移 + 旋转 + 缩放/剪切 |
| `--ecc-local` | 开启局部非刚性细化（默认开启） |
| `--no-ecc-local` | 关闭局部非刚性细化 |
| `--local-block` | 局部块大小，默认 192 原图像素 |
| `--local-step` | 局部块步长，默认 96 原图像素 |
| `--local-sigma` | 位移场平滑 sigma，默认 block/6 |
| `--local-max-shift` | 局部残差最大平移，默认 40 像素 |
| `--local-min-cc` | 局部块 ECC 最低 cc，默认 0.25 |
| `--local-min-gain` | 局部 NCC 至少提升，默认 0.005 |
| `--local-iters` | 每个局部块的 ECC 迭代次数，默认 200 |

### 6.3 预处理

| 参数 | 说明 |
|---|---|
| `--prep clahe` | SIFT 用 CLAHE，默认 |
| `--prep gray` | 灰度 |
| `--prep hema` | 苏木素通道（颜色反卷积） |
| `--prep od` | 光密度 |
| `--prep blur` | 灰度 + 高斯 |
| `--blur-sigma` | SIFT 预处理的高斯 sigma |
| `--ecc-blur-sigma` | ECC 额外低通 sigma，默认 10 |
| `--no-tissue-mask` | SIFT 不限制在组织区域 |

### 6.4 QC / 先验

| 参数 | 默认 | 说明 |
|---|---|---|
| `--max-shift` | 120 | 最大残差平移（原图像素） |
| `--max-rot` | 10 | 最大旋转（度） |
| `--min-scale` / `--max-scale` | 0.9 / 1.1 | 缩放范围 |
| `--min-inliers` | 15 | SIFT 最少内点 |
| `--max-residual` | 3.0 | SIFT 最大中位残差（原图像素） |
| `--min-ecc-cc` | 0.20 | ECC 最低相关系数 |
| `--min-ncc-gain` | 0.0 | 配准后 NCC 至少提升多少 |
| `--allow-worse` | 关闭 | 允许 NCC 变差（默认要求更好） |

### 6.5 输出

| 参数 | 说明 |
|---|---|
| `--save-warped` | 保存 warp 后的 IHC TIFF |
| `--save-matches` | 保存 SIFT 匹配图 |
| `--save-field` | 保存局部非刚性位移场 npz |
| `--copy-he` | flat 模式下也复制 HE 图像 |
| `--he-geo-dir` | HE GeoJSON 目录 |
| `--ihc-geo-dir` | IHC GeoJSON 目录 |
| `--out-geo-dir` | IHC GeoJSON 输出目录；默认 `<out>/ihc_geo_all` |

---

## 7. 结果怎么判断

优先看 `qc/*_qc.png`：

- 第 3 幅 `overlay before`：配准前 HE（红）和 IHC（绿）的错位；
- 第 5 幅 `overlay warped`：配准后应该更黄、红绿分离更少；
- 如果第 5 幅反而更差，说明这个 patch 的 ECC 不可信，应拒绝。

再看 `transforms.csv`：

- `status=accepted` 且 `ncc_after > ncc_before`：可信；
- `status=rejected`：保持原图，不要用它的变换；
- `shift_px` 很大（接近 `--max-shift`）时，要人工抽查 QC；
- `ncc_gain` 很小（<0.02）时，也建议人工抽查；
- `method=ecc+local` 时，重点看 `local_ncc_gain` 和 QC 第 5 幅；
  如果局部 warp 后组织边界明显被拉歪，用 `--no-ecc-local` 关闭。

---

## 8. 局限

1. **全局仿射/平移只能修正整体错位**。`--ecc-local` 可以修正平滑的
   局部错位，但它只是“局部块平移 + 平滑位移场”，不是完整的非刚性模型：
   - 不能修正很小的局部褶皱/撕裂；
   - 低纹理区域靠插值补，可能不准；
   - 如果局部形变很复杂，需要 TPS/BSpline、光流或深度学习方法。
2. **细胞级对齐不要期待 SIFT**。连续切片的不同细胞核形态、IHC 阳性信号
   都会让 SIFT 失败。
3. **低纹理 patch（脂肪、空白、均质组织）** 本身没有足够信息，任何
   配准方法都不可靠；正确做法是跳过，而不是强行配。
4. 变换是在 patch 像素坐标里估的；如果你要用到全片坐标，需要再乘回
   `out_scale` 并加回 `canvas_x0/y0`。`meta.json` 里有这些值。

---

## 9. 依赖

使用工具目录下的 `.venv`：

```bash
.venv/bin/python patch_register_refine.py --help
```

依赖：`opencv-python`、`numpy`、`tifffile`。  
局部非刚性细化用到 `scipy.interpolate.griddata`；没有 scipy 时会退化为
规则网格 + 双三次插值，能跑但位移场质量会差一些。
