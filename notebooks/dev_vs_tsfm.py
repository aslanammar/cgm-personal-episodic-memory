"""Rough dev check on validation windows: PEM run vs a TSFM prediction file restricted to the same origins."""
import sys, os
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
torch.set_num_threads(int(os.environ.get('CGM_THREADS', 2)))
from cgm_lib import ROOT
from cgm_mem import load_series
from cgm_eval import apply
s = load_series(); g = s['g']
z = np.load(ROOT / 'outputs' / 'tsfm' / sys.argv[2]); o_t, P_t = z['o'], z['P']
o, P, _ = apply('dev', sys.argv[1], '', 1, s=s)
idx = {int(x): i for i, x in enumerate(o)}; j = np.array([idx[int(x)] for x in o_t])
for h in (3, 6, 12, 18):
    r = lambda p: np.sqrt(np.mean((p - g[o_t + h]) ** 2))
    print(h * 5, 'tsfm', round(r(P_t[:, h - 1]), 2), 'pem', round(r(P[j, h - 1]), 2), 'persist', round(r(g[o_t]), 2))
