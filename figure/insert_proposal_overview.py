#!/usr/bin/env python3
"""Insert the overview into the existing overall-research section only."""
import argparse
from pathlib import Path
import shutil

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph

STEM = '图1_总体研究思路_实图框架'
CAPTION = '图1 总体研究思路与技术框架：（a）轻量多任务蒸馏；（b）实例级类型蒸馏；（c）目标组织适配与IHC量化路线。'
NOTE = '图中采用真实病理图块及已有预测示例；池化分布为机制示意，IHC轻量适配与量化验证拟开展。'


def insert_paragraph_after(anchor):
    element = OxmlElement('w:p')
    anchor._p.addnext(element)
    return Paragraph(element, anchor._parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir', type=Path, required=True)
    parser.add_argument('--figure-dir', type=Path, default=Path(__file__).resolve().parent / 'output/proposal_overview')
    args = parser.parse_args()
    figures = args.report_dir / 'figures'
    figures.mkdir(exist_ok=True)
    for ext in ['png', 'pdf', 'svg']:
        shutil.copy2(args.figure_dir / f'{STEM}.{ext}', figures / f'{STEM}.{ext}')
    figure = figures / f'{STEM}.png'
    for basename in ['第三部分_1研究方案_重写稿', '专业学位硕士开题报告_再优化稿']:
        md = args.report_dir / f'{basename}.md'
        text = md.read_text()
        marker = f'figures/{STEM}.png'
        if marker not in text:
            anchor = text.index('### （1）总体研究思路与理论基础') if basename.startswith('第三') else text.index('#### （1）总体研究思路与理论基础')
            next_heading = text.index('\n###', anchor + 5)
            old_suffix = text[next_heading:]
            block = f'\n![总体研究思路与技术框架]({marker})\n\n{CAPTION}\n\n{NOTE}\n'
            text = text[:next_heading].rstrip() + '\n' + block + text[next_heading:]
            assert text.endswith(old_suffix)
            md.write_text(text)
        docpath = args.report_dir / f'{basename}.docx'
        doc = Document(docpath)
        if any(p.text == CAPTION for p in doc.paragraphs):
            continue
        paras = doc.paragraphs
        index = next(i for i, p in enumerate(paras) if '总体研究思路与理论基础' in p.text)
        end = next(i for i in range(index + 1, len(paras)) if paras[i].style.name.startswith('Heading'))
        anchor = paras[end - 1]
        unchanged_tail = [p.text for p in paras[end:]]
        picture = insert_paragraph_after(anchor)
        picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
        picture.paragraph_format.line_spacing = 1.0
        picture.paragraph_format.first_line_indent = Cm(0)
        picture.paragraph_format.space_after = Pt(5)
        section = doc.sections[0]
        page_width = section.page_width.cm if section.page_width is not None else 21.0
        width = min(16, page_width - section.left_margin.cm - section.right_margin.cm)
        picture.add_run().add_picture(str(figure), width=Cm(width))
        caption = insert_paragraph_after(picture)
        caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
        caption.paragraph_format.line_spacing = 1.1
        caption.paragraph_format.first_line_indent = Cm(0)
        caption.paragraph_format.space_after = Pt(4)
        run = caption.add_run(CAPTION)
        run.font.size = Pt(10.5)
        note = insert_paragraph_after(caption)
        note.paragraph_format.line_spacing = 1.1
        note.paragraph_format.first_line_indent = Cm(0)
        note.add_run(NOTE).font.size = Pt(9)
        doc.save(docpath)
        updated = Document(docpath)
        all_paras = updated.paragraphs
        new_end = next(i for i, p in enumerate(all_paras) if p.text == paras[end].text)
        assert [p.text for p in all_paras[new_end:]] == unchanged_tail
        print('Inserted:',docpath)


if __name__ == '__main__':
    main()
