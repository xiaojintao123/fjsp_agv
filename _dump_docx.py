import docx
d = docx.Document(r'C:\Users\15971\AppData\Local\Temp\codebuddy-dropped-files\397933dc-029c-4228-bd83-476c71b19bb3\supp1-3520381.docx')
with open('logs_sweep/docx_dump.txt', 'w', encoding='utf-8') as f:
    for i, t in enumerate(d.tables):
        f.write('=' * 70 + '\n')
        f.write(f'TABLE {i}  rows={len(t.rows)} cols={len(t.columns)}\n')
        for r in t.rows:
            cells = [c.text.strip().replace('\n', ' ') for c in r.cells]
            f.write(' | '.join(cells) + '\n')
print('done')
