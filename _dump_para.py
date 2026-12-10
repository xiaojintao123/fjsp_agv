import docx
d = docx.Document(r'C:\Users\15971\AppData\Local\Temp\codebuddy-dropped-files\397933dc-029c-4228-bd83-476c71b19bb3\supp1-3520381.docx')
with open('logs_sweep/docx_para.txt', 'w', encoding='utf-8') as f:
    for i, p in enumerate(d.paragraphs):
        t = p.text.strip()
        if t:
            f.write(f'[{i}] {t}\n')
print('done', len(d.paragraphs))
