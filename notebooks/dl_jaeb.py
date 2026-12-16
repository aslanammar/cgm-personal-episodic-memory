"""Download one Jaeb public dataset via the page's ASP.NET postback (same as clicking the link).
usage: py notebooks/dl_jaeb.py <ctlNN> <outname> [--head]"""
import re, sys, urllib.request, urllib.parse, http.cookiejar, html
from pathlib import Path
u = 'https://public.jaeb.org/datasets/diabetes'
ctl, outname = sys.argv[1], sys.argv[2]
cj = http.cookiejar.CookieJar(); op = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))
op.addheaders = [('User-Agent', 'Mozilla/5.0 (research data download)')]
t = op.open(u).read().decode('utf-8', 'ignore')
fields = dict(re.findall(r'<input type="hidden" name="([^"]+)" id="[^"]*" value="([^"]*)"', t))
fields = {k: html.unescape(v) for k, v in fields.items()}
fields['__EVENTTARGET'] = f'ctl00$CphMain$GridViewPublicDataSets${ctl}$LinkDataset'; fields['__EVENTARGUMENT'] = ''
r = op.open(u, data=urllib.parse.urlencode(fields).encode())
print(r.status, r.headers.get('Content-Type'), r.headers.get('Content-Length'), r.headers.get('Content-Disposition'))
if '--head' in sys.argv:
    b = r.read().decode('utf-8', 'ignore'); txt = re.sub(r'<script.*?</script>', '', b, flags=re.S)
    print(re.sub(r'\s+', ' ', html.unescape(re.sub('<[^>]+>', ' ', txt)))[:2500])
    print(re.findall(r'(?:href|src|action)="([^"]+)"', b)[:40]); sys.exit()
out = Path(__file__).resolve().parents[1] / 'data' / 'raw' / 'jaeb'; out.mkdir(parents=True, exist_ok=True)
with open(out / outname, 'wb') as f:
    n = 0
    while True:
        b = r.read(1 << 20)
        if not b: break
        f.write(b); n += len(b)
print('saved', n)
