"""List Jaeb public diabetes datasets (names + postback targets)."""
import re, urllib.request, html
u = 'https://public.jaeb.org/datasets/diabetes'
t = urllib.request.urlopen(u).read().decode('utf-8', 'ignore')
rows = re.findall(r'<tr[^>]*>(.*?)</tr>', t, re.S)
for r in rows:
    cells = [html.unescape(re.sub('<[^>]+>', ' ', c)).strip() for c in re.findall(r'<td[^>]*>(.*?)</td>', r, re.S)]
    tg = re.findall(r"__doPostBack\(&#39;([^&]+)&#39;", r)
    if cells:
        print(' | '.join(re.sub(r'\s+', ' ', c)[:70] for c in cells), tg[:1])
