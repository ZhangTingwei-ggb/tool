#!/usr/bin/env python3
"""Synchronize GT/KD/ILTD notation while preserving document content/layout."""
import argparse
import io
from pathlib import Path
import re
import shutil
import zipfile

from lxml import etree

SYMBOLS = {'sup': 'GT', 'out': 'KD', 'inst': 'ILTD'}
TEXT_REPLACEMENTS = [
    ('GT+O+I', 'GT+KD+ILTD'), ('GT+O', 'GT+KD'),
    ('O 表示输出蒸馏，I 表示 ILTD', 'GT 表示真实标注监督，KD 专指输出蒸馏，ILTD 表示实例级类型蒸馏'),
]
NS = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
      'm': 'http://schemas.openxmlformats.org/officeDocument/2006/math'}
DEFINITION = '本文中 KD 专指输出蒸馏，ILTD 指实例级类型蒸馏，与实验配置名称一一对应。'


def update_text(text):
    for old, new in TEXT_REPLACEMENTS:
        text = text.replace(old, new)
    text = re.sub(r'GT\+I(?:LTD)*\b', 'GT+ILTD', text)
    text = text.replace(r'\mathcal{L}', 'L')
    for old, new in SYMBOLS.items():
        text = text.replace(r'\mathrm{' + old + '}', r'\mathrm{' + new + '}')
    if '联合目标为：' in text and DEFINITION not in text:
        text = text.replace('，联合目标为：', '。' + DEFINITION + '联合目标为：')
    return text


def replace_across_nodes(nodes, old, new):
    """Replace text spanning Word runs without changing untouched run styles."""
    text = ''.join(n.text or '' for n in nodes)
    starts = [m.start() for m in re.finditer(re.escape(old), text)]
    for start in reversed(starts):
        end = start + len(old)
        offset = 0
        inserted = False
        for node in nodes:
            value = node.text or ''
            left, right = offset, offset + len(value)
            offset = right
            if right <= start or left >= end:
                continue
            a, b = max(0, start - left), min(len(value), end - left)
            node.text = value[:a] + (new if not inserted else '') + value[b:]
            inserted = True


def update_docx(path, figure):
    with zipfile.ZipFile(path) as z:
        records = [(item, z.read(item.filename)) for item in z.infolist()]
    old_xml = next(data for item, data in records if item.filename == 'word/document.xml')
    root = etree.fromstring(old_xml)
    before_text = ''.join(root.xpath('//w:t/text()', namespaces=NS))
    before_numbers = re.findall(r'\d+\.\d+±\d+\.\d+', before_text)
    for p in root.xpath('//w:p', namespaces=NS):
        nodes = p.xpath('.//w:t', namespaces=NS)
        for old, new in TEXT_REPLACEMENTS:
            if old != new:
                replace_across_nodes(nodes, old, new)
        visible = ''.join(n.text or '' for n in nodes)
        for match in set(re.findall(r'GT\+I(?:LTD)*\b', visible)):
            replace_across_nodes(nodes, match, 'GT+ILTD')
        visible = ''.join(n.text or '' for n in nodes)
        if '联合目标为：' in visible and DEFINITION not in visible:
            replace_across_nodes(nodes, '，联合目标为：', '。' + DEFINITION + '联合目标为：')
    for node in root.xpath('//m:t', namespaces=NS):
        if node.text:
            node.text = node.text.replace('ℒ', 'L')
        if node.text in SYMBOLS:
            node.text = SYMBOLS[node.text]
        if node.text == 'L':
            run = node.getparent()
            for prop in run.xpath('./m:rPr/m:scr | ./m:rPr/m:sty', namespaces=NS):
                prop.getparent().remove(prop)
    for sub in root.xpath('//m:sub', namespaces=NS):
        nodes = sub.xpath('.//m:t', namespaces=NS)
        value = ''.join(n.text or '' for n in nodes)
        if value in SYMBOLS and nodes:
            nodes[0].text = SYMBOLS[value]
            for node in nodes[1:]:
                node.text = ''
    after_text = ''.join(root.xpath('//w:t/text()', namespaces=NS))
    assert before_numbers == re.findall(r'\d+\.\d+±\d+\.\d+', after_text)
    xml = etree.tostring(root, xml_declaration=True, encoding='UTF-8', standalone=True)
    # Each report currently contains one embedded overview; the formula-only file has none.
    images = [item.filename for item, _ in records if item.filename.startswith('word/media/')]
    if images:
        assert len(images) == 1, images
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as z:
        for item, data in records:
            if item.filename == 'word/document.xml':
                data = xml
            elif item.filename in images:
                data = figure.read_bytes()
            z.writestr(item, data)
    path.write_bytes(buffer.getvalue())
    print('Updated',path.name,'; experiment mean±std entries:',len(before_numbers))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report-dir', type=Path, required=True)
    args = parser.parse_args()
    base = args.report_dir
    backup = Path('/tmp/opencode/proposal_before_notation')
    backup.mkdir(parents=True, exist_ok=True)
    names = ['第三部分_1研究方案_重写稿', '专业学位硕士开题报告_再优化稿']
    for name in names:
        for ext in ['md', 'docx']:
            p = base / f'{name}.{ext}'
            if not (backup / p.name).exists():
                shutil.copy2(p, backup / p.name)
    for name in names + ['开题报告_公式LaTeX与转换说明']:
        p = base / f'{name}.md'
        before = p.read_text()
        after = update_text(before)
        assert re.findall(r'\d+\.\d+±\d+\.\d+', before) == re.findall(r'\d+\.\d+±\d+\.\d+', after)
        p.write_text(after)
    p = base / '开题报告_公式纯LaTeX.txt'
    p.write_text(update_text(p.read_text()))
    figure_root = Path(__file__).resolve().parent / 'output/proposal_overview'
    stem = '图1_总体研究思路_实图框架'
    for ext in ['png', 'pdf', 'svg']:
        shutil.copy2(figure_root / f'{stem}.{ext}', base / 'figures' / f'{stem}.{ext}')
    for name in names + ['开题报告_可编辑公式']:
        update_docx(base / f'{name}.docx', base / 'figures' / f'{stem}.png')
    guide = base / '开题报告_公式LaTeX与转换说明.md'
    text = guide.read_text()
    if '## 符号统一约定' not in text:
        table = ('## 符号统一约定\n\n'
                 '| 符号 | 含义 | 实验配置名称 |\n| --- | --- | --- |\n'
                 '| `L_{\\mathrm{GT}}` | 真实标注监督 | GT |\n'
                 '| `L_{\\mathrm{KD}}` | 输出蒸馏 | KD |\n'
                 '| `L_{\\mathrm{ILTD}}` | 实例级类型蒸馏 | ILTD |\n\n'
                 'KD 在本文专指输出蒸馏。四组配置统一为 GT、GT+KD、GT+ILTD、GT+KD+ILTD。\n\n')
        text = text.replace('## 逐条复制', table + '## 逐条复制')
        guide.write_text(text)


if __name__ == '__main__':
    main()
