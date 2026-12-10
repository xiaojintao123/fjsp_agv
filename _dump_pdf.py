# -*- coding: utf-8 -*-
import sys, fitz
pdf = r'C:\Users\15971\AppData\Local\Temp\codebuddy-dropped-files\bd601033-b6fd-4cfe-a371-67de17b5bcec\Li 等 - 2025 - Real-Time Scheduling for Flexible Job Shop With AGVs Using Multiagent Reinforcement Learning and Eff.pdf'
doc = fitz.open(pdf)
out = []
for pi, page in enumerate(doc):
    out.append(f'\n===== PAGE {pi+1} =====\n')
    out.append(page.get_text())
with open('logs_sweep/paper_main_pdf.txt', 'w', encoding='utf-8') as f:
    f.write(''.join(out))
print('pages', doc.page_count, 'chars', sum(len(x) for x in out))
