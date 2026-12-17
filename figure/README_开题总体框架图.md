# 开题报告总体研究思路图

`draw_proposal_overview.py` 绘制三分区整体框架图。参考 FKDNuSeg Figure 1 的“模块框架＋真实图像＋关键机制”表达形式，具体内容和素材采用本课题方案，没有截取或搬用参考论文中的组织图像。

## 重新生成

```bash
cd /media/linjiatai/086399513677BED71/zhang/tool/figure
/home/linjiatai/anaconda3/envs/linjiatai_4090/bin/python draw_proposal_overview.py
```

默认输出到 `output/proposal_overview/`：

- `图1_总体研究思路_实图框架.png`：600 dpi，可直接插入 Word。
- 同名 PDF：文字和几何图形为矢量，组织图像内嵌为栅格。
- 同名 SVG：文字和图形可继续编辑，组织图片内嵌；中文显示依赖字体支持。
- `preview.png`：低分辨率检查稿。
- `assets/`：本次使用的真实图块、输出掩膜、IHC/DAB显示图。
- `proposal_overview_sources.json`：原始文件路径、SHA256、裁剪坐标及图像用途。

脚本读取已有预测缓存，不重新训练、不运行模型推理，也不将示意概率向量当成真实模型概率。Matplotlib 中的文字坐标、颜色和模块尺寸集中在 `draw()` 内，可直接修改。

## 内容与素材

（a）展示 Cerberus 教师与 MobileNetV3-Large/ENet 学生、三类任务输出、真实监督和输出蒸馏。组织图像来自 Lizard `glas_23` 与 GlaS `testA_1`；输出示例来自已有教师和 MobileNetV3-Large（输出蒸馏＋ILTD）缓存，训练种子5。三个任务不是同一张组织图像的三种标注，也不表示ENet获得了所示相同预测。

（b）真实实例标注来自 Lizard。七通道柱条只说明核内概率池化与师生匹配机制，不对应缓存中不存在的原始概率。ILTD连线从核类型输出引出。

（c）H&E/IHC 使用项目中已有的 KI67 命名配准图块，核轮廓来自既有原型。DAB使用光密度分解后按图像分位数缩放，仅用于说明信号采样，不用于生成阳性阈值或量化结论。目标身份适配及轻量模型的IHC正式评价属于拟开展环节。

## 放入研究方案

图注：图1 总体研究思路与技术框架：（a）轻量多任务蒸馏；（b）实例级类型蒸馏；（c）目标组织适配与IHC量化路线。

位置：第三部分第1项“研究方案”的“（1）总体研究思路与理论基础”两段正文之后。

`insert_proposal_overview.py` 将图片复制至开题报告 `figures/`，并插入该段之后，保留其余正文。使用现有报告导出环境：

```bash
PYTHONPATH=/tmp/opencode/report_export_deps python insert_proposal_overview.py \
  --report-dir '/media/linjiatai/086399513677BED71/zhang/gra/1.开题报告'
```

依赖：Python 3、Matplotlib、NumPy、SciPy、OpenCV、Pillow；插图脚本另外需要 python-docx。推荐中文字体 Noto Sans CJK，缺失时回退文泉驿。
