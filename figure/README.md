# ICDIP 2027 论文绘图代码

开题报告新增的实图整体框架图使用 `draw_proposal_overview.py`，具体运行方式、素材来源与插图说明见 [README_开题总体框架图.md](README_开题总体框架图.md)。

## 图是不是 Matplotlib 画的？

| 图 | 绘图方式 |
| --- | --- |
| 图1：蒸馏框架 | Matplotlib patches、线条、箭头和文字绘制，导出 PNG、矢量 PDF、SVG |
| 图2：类别 F1 柱状图 | Matplotlib `bar`，误差线为三个训练种子的样本标准差 |
| 图3：逐图 PQ 散点图 | Matplotlib `scatter` 和对角参考线；每个点为一幅图在三个种子上的均值 |
| 图4：效率图 | Matplotlib `barh` 绘制堆叠时间与相对成本 |
| 图5、图6：真实病理对比 | OpenCV、NumPy 处理 RGB、标签掩膜及轮廓叠加；Matplotlib 排列面板并导出高分辨率 PNG/PDF。病理原图本身是栅格图，不是矢量绘制 |
| 候选对比页 | 原稿 `source/render_qualitative_candidates.py` 使用 OpenCV/NumPy 生成叠加，Matplotlib 绘图，Pillow 拼接 JPEG 缩略总览 |
| 公式图 eq1–eq6 | `render_equations.py` 使用 Matplotlib MathText 导出 600 dpi PNG；论文 Word 当前插入的是公式 PNG，如需修改应编辑公式源码并重新渲染 |

## 绘制图1—6

默认读取本稿已保存的数据和预测缓存，不重新训练或推理模型；输出写入本目录的 `output/`，不会覆盖论文目录中的原图。

```bash
PY=/home/linjiatai/anaconda3/envs/linjiatai_4090/bin/python
PAPER="/media/linjiatai/086399513677BED71/zhang/gra/0.会议/ICDIP2027_投稿稿件"
OUT="/media/linjiatai/086399513677BED71/zhang/tool/figure/output"

$PY draw_fig1_framework.py --out "$OUT"
$PY plot_fig2_4_statistics.py --manuscript-dir "$PAPER" --out "$OUT"
$PY plot_fig5_6_real_image.py --manuscript-dir "$PAPER" --out "$OUT"
$PY render_equations.py --out "$OUT/equations"
```

如需直接替换论文中的图，请自行确认后将所选 PNG/PDF 放入稿件 `figures/` 并重新构建 Word/PDF。

## 数据依赖与文件用途

- 图1与公式图只依赖本目录的脚本。
- 图2、3、4读取稿件 `data/summary.json`、`data/paired_image_pq.csv` 和 `data/tables.json`。
- 图5、6读取 `实图对比候选/` 下的预测缓存、候选索引、原图及标签；真实图像路径记在 `prediction_provenance.json` 中。
- 当前图5第三行使用 N04 `crag_31`，分型错误为KD 77/259、KD+ILTD 56/259；前两行沿用 `glas_23`。正文与本目录绘图脚本已同步。
- `render_qualitative_candidates.py` 与 `build_manuscript.py` 仍保存在论文 `source/` 内；前者用于重新生成全套候选图，后者用于构建论文 Word/Markdown，而不是只画图。
- 统计图数据是在整理实验表格时由 `source/prepare_data_and_figures.py` 汇总得到；单独重画统计图不需要再次读取 Excel 或训练 CSV。

依赖：Python 3、Matplotlib、NumPy、OpenCV-Python；图5、图6另需要 SciPy。图1以 PDF/SVG 导出时，绘图形状和文字是矢量元素；图2—4含矢量绘图元素；图5—6的组织图像是栅格，标注和版式由 Matplotlib 绘制。
