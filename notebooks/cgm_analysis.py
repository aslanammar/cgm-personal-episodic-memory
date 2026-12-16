"""Final analysis: tables of the frozen comparison (test partition), paired statistics, strata, external cohorts.

Inputs (all produced by the scripts in this folder):
  outputs/final/{pem,none}_s{seed}_testpred.npz        PEM and no-memory network, 3 seeds (o, P[n,4] at h=3,6,12,18)
  outputs/final/*_ft*_testpred.npz                      per-participant fine-tuning comparators
  outputs/baselines/{persistence,ridge,lgbm,knn,lgbm_mem}_p2.npz   classical comparators (o, P[n,18])
  outputs/kaggle/gpu_pp.txt, gpu_summary.csv           LSTM / TSFM per-participant RMSE parsed from the Kaggle log
  outputs/final/*__ucht_p2.npz, outputs/lodo/*         external cohort and leave-one-dataset-out predictions
Outputs: outputs/tables/*.csv and *.md
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cgm_lib import ROOT, HORIZONS
from cgm_mem import load_series, origins, eval_subset
from cgm_metrics import per_subject, clarke_zones, time_lag, boot_mean_ci, paired_test, holm

TAB = ROOT / 'outputs' / 'tables'; TAB.mkdir(parents=True, exist_ok=True)
FIN = ROOT / 'outputs' / 'final'; BAS = ROOT / 'outputs' / 'baselines'
SEEDS = (42, 123, 2026)


def load_local(s, o_all):
    """method -> dict h -> prediction aligned with o_all (NaN where missing)."""
    idx = {int(x): i for i, x in enumerate(o_all)}
    M = {}
    def put(name, o, P, cols):
        arr = {h: np.full(len(o_all), np.nan, np.float32) for h in HORIZONS}
        pos = np.array([idx.get(int(x), -1) for x in o]); ok = pos >= 0
        for h, c in zip(HORIZONS, cols): arr[h][pos[ok]] = P[ok, c]
        M[name] = arr
    for b in ('persistence', 'ridge', 'lgbm', 'knn', 'lgbm_mem'):
        f = BAS / f'{b}_p2.npz'
        if f.exists(): z = np.load(f); put(b, z['o'], z['P'], [h - 1 for h in HORIZONS])
    for m in ('pem', 'none'):
        got = []
        for sd in SEEDS:
            f = FIN / f'{m}_s{sd}_testpred.npz'
            if f.exists(): z = np.load(f); put(f'{m}_s{sd}', z['o'], z['P'], range(4)); got.append(f'{m}_s{sd}')
        if got: M[f'{m}_ens'] = {h: np.mean([M[g][h] for g in got], 0) for h in HORIZONS}
    for f in sorted(FIN.glob('*_ft*_testpred.npz')):
        z = np.load(f); put(f.stem.replace('_testpred', ''), z['o'], z['P'], range(4))
    return M


def subject_table(s, o, M, keep=None):
    """long DataFrame: method, h, subj, rmse, mae."""
    rows = []
    for name, P in M.items():
        for h in HORIZONS:
            ok = (s['pos'][o] + h <= s['seglen'][o] - 1) & np.isfinite(P[h])
            if keep is not None: ok &= keep
            if ok.sum() == 0: continue
            d = per_subject(s['subj'][o[ok]], s['g'][o[ok] + h], P[h][ok])
            rows.append(pd.DataFrame({'method': name, 'h': h * 5, 'subj': d.index, 'rmse': d.rmse.values, 'mae': d.mae.values}))
    return pd.concat(rows, ignore_index=True)


def read_kaggle_pp(path, setname):
    """Parse 'method|set|h|v,v,...' lines (RMSE*10) aligned to 'subjects_<set>|...'."""
    if not Path(path).exists(): return pd.DataFrame()
    lines = Path(path).read_text().splitlines(); subj = {}
    rows = []
    for l in lines:
        if l.startswith('subjects_'):
            k, v = l.split('|'); subj[k.replace('subjects_', '')] = [int(x) for x in v.split(',') if x]
    for l in lines:
        if l.startswith('subjects_') or '|' not in l: continue
        m, st, h, v = l.split('|')
        if st != setname: continue
        vals = [float(x) / 10 if x else np.nan for x in v.split(',')]
        rows.append(pd.DataFrame({'method': m, 'h': int(h), 'subj': subj[st][:len(vals)], 'rmse': vals}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def summarise(T, ds_of, order):
    out = []
    for m in order:
        for h in sorted(T.h.unique()):
            d = T[(T.method == m) & (T.h == h)].dropna(subset=['rmse'])
            if len(d) == 0: continue
            mu, lo, hi = boot_mean_ci(d.rmse.values, ds_of[d.subj.values])
            out.append(dict(method=m, h=h, n=len(d), rmse=mu, sd=d.rmse.std(), lo=lo, hi=hi,
                            mae=d.mae.mean() if 'mae' in d and d.mae.notna().any() else np.nan))
    return pd.DataFrame(out)


def paired(T, ref, others, ds_of, hs=(30, 60)):
    out = []
    for h in hs:
        a = T[(T.method == ref) & (T.h == h)].set_index('subj').rmse
        res = []
        for m in others:
            b = T[(T.method == m) & (T.h == h)].set_index('subj').rmse
            j = a.index.intersection(b.index); j = j[np.isfinite(a[j]) & np.isfinite(b[j])]
            if len(j) < 5: continue
            r = paired_test(a[j].values, b[j].values, ds_of[j.values]); r.update(method=m, h=h, n=len(j)); res.append(r)
        if res:
            adj = holm([r['p_wilcoxon'] for r in res])
            for r, p in zip(res, adj): r['p_holm'] = p
            out += res
    return pd.DataFrame(out)


def main():
    s = load_series(); ds_of = s['subjects'].dataset.values
    o = origins(s, 2, min_future=3)
    M = load_local(s, o)
    T = subject_table(s, o, M)
    K = read_kaggle_pp(ROOT / 'outputs' / 'kaggle' / 'gpu_pp.txt', 'all')
    T = pd.concat([T, K], ignore_index=True) if len(K) else T
    order = [m for m in ['persistence', 'ridge', 'lgbm', 'lstm_s42', 'chronos2_144', 'knn', 'none_ens', 'none_s42', 'none_ft',
                         'lgbm_mem', 'pem_s42', 'pem_ens'] if m in set(T.method)] + \
            sorted(m for m in set(T.method) if m.startswith(('none_s', 'pem_s', 'none_s42_ft', 'pem_s42_ft')) and m not in ('none_s42', 'pem_s42'))
    T.to_csv(TAB / 'subjects_all_windows.csv', index=False)
    S = summarise(T, ds_of, order); S.to_csv(TAB / 'main_all_windows.csv', index=False)
    print(S.round(3).to_string())
    # per-dataset 30-min
    T30 = T[T.h == 30].copy(); T30['dataset'] = ds_of[T30.subj.values]
    pdtab = T30.pivot_table(index='dataset', columns='method', values='rmse', aggfunc='mean')
    pdtab.loc['Overall'] = T30.groupby('method').rmse.mean(); pdtab.round(2).to_csv(TAB / 'per_dataset_30min.csv')
    print(pdtab.round(2).to_string())
    ref = 'pem_ens' if 'pem_ens' in set(T.method) else 'pem_s42'
    P = paired(T, ref, [m for m in order if m != ref], ds_of); P.to_csv(TAB / 'paired_vs_pem.csv', index=False)
    print(P.round(4).to_string())
    # subset (TSFM long context)
    sub = set(eval_subset(s).tolist()); keep = np.array([x in sub for x in o.tolist()])
    Ts = subject_table(s, o, M, keep)
    Ks = read_kaggle_pp(ROOT / 'outputs' / 'kaggle' / 'gpu_pp.txt', 'subset')
    if len(Ks): Ts = pd.concat([Ts, Ks], ignore_index=True)
    Ts.to_csv(TAB / 'subjects_subset.csv', index=False)
    Ss = summarise(Ts, ds_of, sorted(set(Ts.method))); Ss.to_csv(TAB / 'main_subset.csv', index=False)
    Ps = paired(Ts, ref, [m for m in sorted(set(Ts.method)) if m != ref], ds_of); Ps.to_csv(TAB / 'paired_subset.csv', index=False)
    print(Ss.round(3).to_string()); print(Ps.round(4).to_string())
    # strata, Clarke, lag for local methods
    rows = []
    for name, Pm in M.items():
        for h in HORIZONS:
            ok = (s['pos'][o] + h <= s['seglen'][o] - 1) & np.isfinite(Pm[h])
            y, p, sb = s['g'][o[ok] + h], Pm[h][ok], s['subj'][o[ok]]
            z = clarke_zones(y, p); r = dict(method=name, h=h * 5)
            for nm, msk in (('hypo', y < 70), ('in', (y >= 70) & (y <= 180)), ('hyper', y > 180)):
                dd = per_subject(sb, y, p, msk); r[f'rmse_{nm}'] = dd.rmse.mean(); r[f'n_{nm}'] = int(msk.sum())
            r.update(clarkeA=np.mean(z == 'A') * 100, clarkeAB=np.mean(np.isin(z, ['A', 'B'])) * 100,
                     lag_min=time_lag(o[ok], h, p, s['g'], s['seg']) * 5)
            rows.append(r)
    pd.DataFrame(rows).to_csv(TAB / 'clinical_strata.csv', index=False)
    print(pd.DataFrame(rows).round(2).to_string())


if __name__ == '__main__':
    main()
