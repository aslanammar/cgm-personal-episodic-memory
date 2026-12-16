"""Per-dataset validation comparison of dev runs. usage: py notebooks/dev_compare.py out_dir runA runB [...]"""
import sys, os
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
torch.set_num_threads(int(os.environ.get('CGM_THREADS', 2)))
from cgm_mem import load_series
from cgm_eval import apply
from cgm_metrics import per_subject

out_dir, runs = sys.argv[1], sys.argv[2:]
s = load_series(); ds = s['subjects'].dataset.values
tab = {}
for r in runs:
    o, P, ev = apply(out_dir, r, '', 1, s=s)
    for h in (6, 12):
        ok = s['pos'][o] + h <= s['seglen'][o] - 1
        d = per_subject(s['subj'][o][ok], s['g'][o[ok] + h], P[ok, h - 1])
        d['ds'] = ds[d.index]
        tab[(r, h * 5)] = d.groupby('ds').rmse.mean()
        tab[(r, h * 5)]['ALL'] = d.rmse.mean()
print(pd.DataFrame(tab).round(2).to_string())
