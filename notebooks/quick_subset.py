"""Quick participant-mean RMSE of saved test predictions on all windows and on the fixed subset."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cgm_lib import ROOT, HORIZONS
from cgm_mem import load_series, eval_subset
s = load_series(); sub = set(eval_subset(s).tolist()); g = s['g']
for f in sys.argv[1:]:
    z = np.load(ROOT / f); o, P = z['o'], z['P']; cols = range(4) if P.shape[1] == 4 else [h - 1 for h in HORIZONS]
    keep = np.array([x in sub for x in o.tolist()]); res = {}
    for name, k in (('all', np.ones(len(o), bool)), ('subset', keep)):
        r = []
        for c, h in zip(cols, HORIZONS):
            ok = k & (s['pos'][o] + h <= s['seglen'][o] - 1); e = P[ok, c] - g[o[ok] + h]; sb = s['subj'][o[ok]]
            rr = np.sqrt(np.bincount(sb, e ** 2) / np.maximum(np.bincount(sb), 1)); r.append(round(float(rr[np.bincount(sb) > 0].mean()), 3))
        res[name] = r
    print(f, res)
