"""Evaluation metrics: participant-level RMSE/MAE, glycaemic strata, Clarke error grid, time lag, bootstrap, Wilcoxon."""
import numpy as np, pandas as pd
from scipy import stats


def per_subject(subj, y, p, mask=None):
    """Return DataFrame indexed by participant with rmse, mae, n (participants with no rows omitted)."""
    if mask is not None: subj, y, p = subj[mask], y[mask], p[mask]
    e = p - y
    d = pd.DataFrame({'s': subj, 'se': e ** 2, 'ae': np.abs(e)}).groupby('s').agg(mse=('se', 'mean'), mae=('ae', 'mean'), n=('se', 'size'))
    d['rmse'] = np.sqrt(d.mse); return d


def clarke_zones(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    z = np.full(len(y), 'B', dtype='<U1')
    A = ((y <= 70) & (p <= 70)) | ((p <= 1.2 * y) & (p >= 0.8 * y))
    E = ((y >= 180) & (p <= 70)) | ((y <= 70) & (p >= 180))
    C = (((y >= 70) & (y <= 290)) & (p >= y + 110)) | (((y >= 130) & (y <= 180)) & (p <= (7 / 5) * y - 182))
    D = ((y >= 240) & (p >= 70) & (p <= 180)) | ((y <= 175 / 3) & (p <= 180) & (p >= 70)) | (((y >= 175 / 3) & (y <= 70)) & (p >= (6 / 5) * y))
    z[D] = 'D'; z[C] = 'C'; z[E] = 'E'; z[A] = 'A'
    return z


def time_lag(o, h, P_h, g, seg, max_lag=None):
    """Lag (in steps) k in [0, h] minimising MSE between forecast series p(t+h) and observed g(t+h-k),
    computed over all forecasts pooled (persistence -> h). o origins, P_h predictions for horizon h."""
    max_lag = h if max_lag is None else max_lag
    tgt = o + h
    best, bk = np.inf, 0
    for k in range(0, max_lag + 1):
        ok = seg[tgt - k] == seg[tgt]
        m = np.mean((P_h[ok] - g[tgt[ok] - k]) ** 2)
        if m < best: best, bk = m, k
    return bk


def boot_mean_ci(x, strata=None, B=2000, seed=0):
    """Participant-level bootstrap CI of the mean (stratified by dataset if strata given)."""
    x = np.asarray(x, float); rng = np.random.default_rng(seed); n = len(x)
    if strata is None:
        bs = x[rng.integers(0, n, (B, n))].mean(1)
    else:
        strata = np.asarray(strata); groups = [np.where(strata == u)[0] for u in np.unique(strata)]
        bs = np.zeros(B)
        for b in range(B):
            idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups]); bs[b] = x[idx].mean()
    return float(x.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def paired_test(a, b, strata=None, B=2000, seed=0):
    """a, b per-participant RMSE (same order). Returns mean diff (a-b), bootstrap 95% CI, Wilcoxon p."""
    d = np.asarray(a) - np.asarray(b)
    m, lo, hi = boot_mean_ci(d, strata, B, seed)
    p = stats.wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
    return dict(diff=m, lo=lo, hi=hi, p_wilcoxon=float(p), frac_better=float(np.mean(d < 0)))


def holm(pvals):
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p); adj = np.zeros(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1.0, run)
    return adj
