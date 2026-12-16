"""Download UCHTT1DM glucose files (CC BY-NC-ND 4.0; used for evaluation only, not redistributed)."""
import urllib.request
from pathlib import Path
out = Path(__file__).resolve().parents[1] / 'data' / 'raw' / 'ucht'; out.mkdir(parents=True, exist_ok=True)
subs = [f'HT_{i:02d}' for i in range(1, 12)] + [f'T1DM_{i:02d}' for i in range(2, 11)]
base = 'https://raw.githubusercontent.com/fisiologiacuantitativauc/UC_HT_T1DM/main/'
for s in subs:
    urllib.request.urlretrieve(base + f'{s}/Glucose.xlsx', out / f'{s}_Glucose.xlsx')
urllib.request.urlretrieve(base + 'README.md', out / 'README.md')
print(len(list(out.glob('*.xlsx'))))
