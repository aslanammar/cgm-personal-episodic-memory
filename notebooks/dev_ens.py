"""Validation check of simple prediction averaging. usage: py notebooks/dev_ens.py out_dir run [baseline_name ...]"""
import sys, os
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
torch.set_num_threads(int(os.environ.get('CGM_THREADS', 3)))
from cgm_lib import ROOT
from cgm_mem import load_series
from cgm_eval import apply
from cgm_train import evaluate

s = load_series(); out_dir, run, bases = sys.argv[1], sys.argv[2], sys.argv[3:]
o, P, ev = apply(out_dir, run, '', 1, s=s); print(run, {k: round(v, 3) for k, v in ev.items()})
np.savez_compressed(ROOT / 'outputs' / out_dir / f'{run}__main_p1.npz', o=o, P=P.astype(np.float32))
for b in bases:
    z = np.load(ROOT / 'outputs' / 'baselines' / f'{b}_p1.npz'); assert (z['o'] == o).all()
    Pb = z['P']
    for w in (0.3, 0.5, 0.7):
        Pe = P.copy()
        for h in (3, 6, 12, 18): Pe[:, h - 1] = w * P[:, h - 1] + (1 - w) * Pb[:, h - 1]
        print(b, 'w_pem', w, {k: round(v, 3) for k, v in evaluate(s, o, Pe).items()})
