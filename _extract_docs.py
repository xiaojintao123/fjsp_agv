import sys, os
from PyPDF2 import PdfReader

pdf = r"C:\Users\15971\AppData\Local\Temp\codebuddy-dropped-files\84e3b35b-22b5-4648-8ace-fe2ffa9ef567\Li 等 - 2025 - Real-Time Scheduling for Flexible Job Shop With AGVs Using Multiagent Reinforcement Learning and Eff.pdf"
out = r"logs_sweep\paper_main.txt"
r = PdfReader(pdf)
with open(out, "w", encoding="utf-8") as f:
    for i, p in enumerate(r.pages):
        t = p.extract_text() or ""
        f.write(f"\n===== PAGE {i+1} =====\n")
        f.write(t)
print("pages:", len(r.pages), "->", out)

import docx
docx_path = r"C:\Users\15971\AppData\Local\Temp\codebuddy-dropped-files\dc961c76-3229-4ba6-8920-7b909e7937b4\supp1-3520381.docx"
out2 = r"logs_sweep\paper_supp.txt"
d = docx.Document(docx_path)
with open(out2, "w", encoding="utf-8") as f:
    for para in d.paragraphs:
        f.write(para.text + "\n")
    for ti, tbl in enumerate(d.tables):
        f.write(f"\n===== TABLE {ti+1} =====\n")
        for row in tbl.rows:
            f.write(" | ".join(c.text for c in row.cells) + "\n")
print("docx ->", out2)
