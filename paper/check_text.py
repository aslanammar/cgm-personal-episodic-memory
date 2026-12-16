"""Quick check of the manuscript body: abstract word count, leftover placeholders, paragraphs matching a pattern."""
import re, sys
from docx import Document
d = Document(sys.argv[1]); P = [p.text for p in d.paragraphs]
i = P.index('Abstract'); print('abstract words:', len(P[i + 1].split()))
for p in P:
    if re.search(r'pending|_TEXT|GITHUB_URL', p): print('PLACEHOLDER:', p[:120])
for pat in sys.argv[2:]:
    for p in P:
        if pat in p: print('>>', p[:900], '\n')
