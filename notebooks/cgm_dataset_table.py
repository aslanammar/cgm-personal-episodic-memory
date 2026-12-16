"""Table of cohorts: participants, record length, evaluable participants, test windows (30 min), glycaemic summary."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cgm_lib import ROOT
from cgm_mem import load_series, origins
POP = {'AZT1D': 'T1D (AID)', 'BIG_IDEA_LAB': 'PreD, ND', 'Bris-T1D Open': 'T1D', 'CGMacros': 'T2D, PreD, ND', 'Colas2019': 'T2D, ND',
       'D1NAMO': 'T1D', 'HUPA-UCM': 'T1D', 'Hall2018': 'T2D, PreD, ND', 'ShanghaiT1DM': 'T1D', 'ShanghaiT2DM': 'T2D',
       'T1DM-UOM': 'T1D', 'UCHTT1DM': 'T1D, ND'}
rows = []
for tag in ('', 'ucht'):
    s = load_series(tag); sub = s['subjects']; o = origins(s, 2, min_future=6)
    for D, g in sub.groupby('dataset'):
        idx = g.idx.values; m = np.isin(s['subj'], idx); gv = s['g'][m]
        ev = np.isin(s['subj'][o], idx)
        rows.append(dict(dataset=D, population=POP.get(D, ''), participants=len(g), median_days=np.median((g.n_train + g.n_test) / 288),
                         evaluable=len(np.unique(s['subj'][o][ev])), test_windows_30=int(ev.sum()), mean_glucose=gv.mean(),
                         pct_below70=100 * np.mean(gv < 70), pct_above180=100 * np.mean(gv > 180)))
T = pd.DataFrame(rows); T.to_csv(ROOT / 'outputs' / 'tables' / 'datasets.csv', index=False); print(T.round(1).to_string())
