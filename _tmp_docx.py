# -*- coding: utf-8 -*-
"""抽取补充材料 docx 的纯文本（无第三方依赖）。"""
import re
import sys
import zipfile

src = sys.argv[1]
dst = sys.argv[2] if len(sys.argv) > 2 else 'logs/_supp.txt'

with zipfile.ZipFile(src) as z:
    xml = z.read('word/document.xml').decode('utf-8', errors='ignore')

# 段落与表格单元格 -> 换行
xml = xml.replace('</w:p>', '\n').replace('</w:tc>', '\t').replace('</w:tr>', '\n')
xml = re.sub(r'<w:tab[^>]*/>', '\t', xml)
text = re.sub(r'<[^>]+>', '', xml)
text = (text.replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>')
            .replace('&quot;', '"').replace('&apos;', "'"))
lines = [ln.strip() for ln in text.split('\n')]
out = '\n'.join(ln for ln in lines if ln)

with open(dst, 'w', encoding='utf-8') as f:
    f.write(out)
print(f'已写出 {dst}，{len(out)} 字符，{out.count(chr(10)) + 1} 行')
