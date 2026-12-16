"""Classical comparators on identical windows: persistence, ridge AR on the 12-h context, LightGBM on context features,
and the analogue (kNN) forecast of the personal memory alone.

usage: py notebooks/cgm_baselines.py [val|test]
Writes outputs/baselines/<method>_<part>.npz with origins o and predictions P [n,18] (absolute mg/dL).
"""
import sys, os, time, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cgm_lib import ROOT, CTX, HORIZONS
from cgm_mem import load_series, origins, knn_personal, HMAX
from cgm_train import evaluate, DEFAULT

OUT = ROOT / 'outputs' / 'baselines'; OUT.mkdir(parents=True, exist_ok=True)


def ctx_matrix(s, o, L=CTX):
    g = s['g']; W = g[o[:, None] + np.arange(-L + 1, 1)[None]]
    return W


def feats(s, o):
    """Hand-crafted features for LightGBM: recent values, differences, window stats, time of day."""
    W = ctx_matrix(s, o); last = W[:, -1:]
    rec = W[:, -24:] - last                       # last 2 h relative to last value
    d = np.diff(W[:, -13:], axis=1)               # last 1 h of 5-min differences
    stats = np.stack([W.mean(1), W.std(1), W.min(1), W.max(1), W[:, -36:].mean(1), W[:, -36:].std(1),
                      W[:, -1] - W[:, -7], W[:, -1] - W[:, -13], W[:, -1] - W[:, -37]], 1)
    ang = 2 * np.pi * s['tod'][o]
    return np.concatenate([rec, d, stats, last, np.cos(ang)[:, None], np.sin(ang)[:, None]], 1).astype(np.float32)


def main():
    part = {'val': 1, 'test': 2}[sys.argv[1] if len(sys.argv) > 1 else 'val']
    s = load_series(); g = s['g']
    o_fit = origins(s, 0, stride=6)                 # fitting windows (stride 30 min)
    if part == 2:  # final classical models are fitted on fit + val (both training portion)
        o_fit = np.concatenate([o_fit, origins(s, 1, stride=6)])
    o = origins(s, part, min_future=3)
    res = {}
    # persistence
    P = np.repeat(g[o][:, None], HMAX, 1); np.savez_compressed(OUT / f'persistence_p{part}.npz', o=o, P=P); res['persistence'] = evaluate(s, o, P)
    # ridge AR on 12-h context (relative to last value), one closed-form fit per step
    from sklearn.linear_model import Ridge
    Xf = ctx_matrix(s, o_fit); Xf = np.concatenate([Xf[:, :-1] - Xf[:, -1:], Xf[:, -1:]], 1)
    Yf = g[o_fit[:, None] + np.arange(1, HMAX + 1)] - g[o_fit][:, None]
    X = ctx_matrix(s, o); X = np.concatenate([X[:, :-1] - X[:, -1:], X[:, -1:]], 1)
    r = Ridge(alpha=10.0).fit(Xf, Yf); P = g[o][:, None] + r.predict(X)
    np.savez_compressed(OUT / f'ridge_p{part}.npz', o=o, P=P.astype(np.float32)); res['ridge'] = evaluate(s, o, P)
    # LightGBM per evaluated horizon (3, 6, 12, 18); other steps linearly interpolated (not evaluated)
    import lightgbm as lgb
    Ff, F = feats(s, o_fit), feats(s, o)
    P = np.repeat(g[o][:, None], HMAX, 1).astype(np.float32)
    for h in HORIZONS:
        y = g[o_fit + h] - g[o_fit]
        m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=100, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=int(os.environ.get('CGM_THREADS', 4)))
        m.fit(Ff, y); P[:, h - 1] = g[o] + m.predict(F)
    np.savez_compressed(OUT / f'lgbm_p{part}.npz', o=o, P=P); res['lgbm'] = evaluate(s, o, P)
    # analogue forecast alone (personal memory, K=32, default key)
    nb, d = knn_personal(s, o, DEFAULT['key'], K=32)
    m = nb >= 0; nbc = np.maximum(nb, 0)
    fut = g[nbc[..., None] + np.arange(1, HMAX + 1)] - g[nbc][..., None]
    P = g[o][:, None] + (fut * m[..., None]).sum(1) / np.maximum(m.sum(1), 1)[:, None]
    np.savez_compressed(OUT / f'knn_p{part}.npz', o=o, P=P.astype(np.float32)); res['knn'] = evaluate(s, o, P)
    # LightGBM + personal-memory summary features (model-agnostic check of the memory effect)
    def memfeats(oo):
        nb, d = knn_personal(s, oo, DEFAULT['key'], K=32)
        m = nb >= 0; nbc = np.maximum(nb, 0); cnt = np.maximum(m.sum(1), 1)
        F = [m.sum(1)[:, None], (np.sqrt(np.where(m, d, 0)).sum(1) / cnt)[:, None], np.log1p((oo[:, None] - nbc).clip(0) / 288).mean(1)[:, None]]
        for h in HORIZONS:
            fut = np.where(m, g[nbc + h] - g[nbc], np.nan)
            F += [np.nanmean(fut, 1)[:, None], np.nanstd(fut, 1)[:, None], np.nanmean(fut[:, :8], 1)[:, None], np.nanmedian(fut, 1)[:, None]]
        return np.nan_to_num(np.concatenate(F, 1)).astype(np.float32)
    Mf, M = memfeats(o_fit), memfeats(o)
    Ff2, F2 = np.concatenate([Ff, Mf], 1), np.concatenate([F, M], 1)
    P = np.repeat(g[o][:, None], HMAX, 1).astype(np.float32)
    for h in HORIZONS:
        y = g[o_fit + h] - g[o_fit]
        m = lgb.LGBMRegressor(n_estimators=600, learning_rate=0.05, num_leaves=63, min_child_samples=100, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, verbose=-1, n_jobs=int(os.environ.get('CGM_THREADS', 4)))
        m.fit(Ff2, y); P[:, h - 1] = g[o] + m.predict(F2)
    np.savez_compressed(OUT / f'lgbm_mem_p{part}.npz', o=o, P=P); res['lgbm_mem'] = evaluate(s, o, P)
    json.dump(res, open(OUT / f'classical_p{part}.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
