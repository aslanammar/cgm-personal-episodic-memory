"""Print the tables of a .docx (quick check)."""
import sys
from docx import Document
d = Document(sys.argv[1])
for i, t in enumerate(d.tables):
    if len(sys.argv) > 2 and str(i) not in sys.argv[2].split(','): continue
    print(f'--- table {i}')
    for r in t.rows: print(' | '.join(c.text for c in r.cells))
