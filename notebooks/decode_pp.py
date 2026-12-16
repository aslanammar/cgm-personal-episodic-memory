"""Decode the base-36 per-participant RMSE lines copied from the Kaggle log and verify them against JS checksums.
usage: py notebooks/decode_pp.py   -> writes outputs/kaggle/gpu_pp.txt (method|set|h|v,...) and prints checksums."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cgm_lib import ROOT
from cgm_mem import load_series, origins, eval_subset
K = ROOT / 'outputs' / 'kaggle'
lines = []
for f in sorted(K.glob('gpu_pp_enc*.txt')):
    lines += [l for l in f.read_text().splitlines() if '#' in l and not l.startswith('#')]
out = {'pp': [], 'ppucht': []}
for tag, s in (('pp', load_series()), ('ppucht', load_series('ucht'))):
    sa = sorted(set(s['subj'][origins(s, 2, min_future=3)].tolist()))
    ss = sorted(set(s['subj'][eval_subset(s)].tolist())) if tag == 'pp' else []
    out[tag] += ['subjects_all|' + ','.join(map(str, sa)), 'subjects_subset|' + ','.join(map(str, ss))]
seen = set()
for l in lines:
    tag, rest = l.split('#', 1); m, st, h, v = rest.split('|')
    if (tag, m, st, h) in seen: continue
    seen.add((tag, m, st, h))
    vals = [None if v[i:i + 2] == 'zz' else int(v[i:i + 2], 36) for i in range(0, len(v), 2)]
    print(tag, m, st, h, len(vals), sum(x for x in vals if x is not None))
    out[tag].append(f"{m}|{st}|{h}|" + ','.join('' if x is None else str(x) for x in vals))
(K / 'gpu_pp.txt').write_text('\n'.join(out['pp']) + '\n')
(K / 'gpu_pp_ucht.txt').write_text('\n'.join(out['ppucht']) + '\n')
