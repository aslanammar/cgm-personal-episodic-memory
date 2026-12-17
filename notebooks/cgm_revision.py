"""Revision analyses requested by the internal review (2026-12-17). All use the frozen models; no retraining.

usage: py notebooks/cgm_revision.py [mem28|frozen|primary|subgroups|hypo|published|tod|ablation3|lstmconv|all]
  mem28      PEM (3 seeds) with memory capped to the most recent 28 days on the TSFM subset (same cap as the TSFMs)
  frozen     PEM (3 seeds) with memory frozen at the end of the training portion (no test-period episodes)
  primary    protocol primary endpoint = seed mean of per-participant RMSE; seed-matched paired tests
  subgroups  T1D vs other cohorts; gain vs available history
  hypo       event metrics for predicted hypoglycaemia (<70 mg/dL) and MARD at 30 / 60 min
  published  participant-weighted pooled published GlucoFM-Bench 30-min RMSE vs PEM on the same cohorts
  tod        hour of the steepest mean glucose rise per cohort (local-time sanity check of time of day)
Outputs: outputs/tables/rev_*.csv
"""
import sys, os, json
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
torch.set_num_threads(int(os.environ.get('CGM_THREADS', 2)))
from cgm_lib import ROOT, HORIZONS
from cgm_mem import load_series, origins, eval_subset, HMAX
from cgm_metrics import per_subject, boot_mean_ci, paired_test, holm
from cgm_train import PEM, Batcher, predict, evaluate, mem_bounds, mem_for
from cgm_analysis import read_kaggle_pp

TAB = ROOT / 'outputs' / 'tables'; FIN = ROOT / 'outputs' / 'final'; REV = ROOT / 'outputs' / 'revision'
REV.mkdir(parents=True, exist_ok=True)
SEEDS = (42, 123, 2026)
what = sys.argv[1] if len(sys.argv) > 1 else 'all'
T1D = {'D1NAMO', 'ShanghaiT1DM', 'HUPA-UCM', 'T1DM-UOM', 'Bris-T1D Open', 'AZT1D'}


def subj_rmse(s, o, P, cols=range(4)):
    rows = []
    for j, h in zip(cols, HORIZONS):
        ok = (s['pos'][o] + h <= s['seglen'][o] - 1) & np.isfinite(P[:, j])
        d = per_subject(s['subj'][o[ok]], s['g'][o[ok] + h], P[ok, j])
        rows.append(pd.DataFrame({'h': h * 5, 'subj': d.index, 'rmse': d.rmse.values}))
    return pd.concat(rows, ignore_index=True)


def run_pem(s, name, o, cache_tag, max_days=None, freeze=False):
    """Apply frozen PEM run `name` at origins o. max_days: memory window (k-NN re-searched inside it).
    freeze: only episodes whose whole 90-min future lies before the test partition (memory frozen at training end)."""
    cfg = json.load(open(FIN / f'{name}.json'))['cfg']
    for k in ('key', 'key2'):
        if cfg.get(k):
            cfg[k] = {**cfg[k], **({'max_age_days': max_days} if max_days else {}), **({'freeze_before_test': True} if freeze else {})}
    m = PEM(cfg['ctx_len'], cfg['K'], cfg['hid'], True, cfg['drop'], cfg.get('an_key', 0), len(mem_bounds(cfg)))
    m.load_state_dict(torch.load(FIN / f'{name}.pt')); B = Batcher(s, cfg['ctx_len'], cfg.get('an_key', 0), mem_bounds(cfg))
    nb, d = mem_for(s, o, cfg, cache_tag)
    nb = nb.copy()
    if max_days is not None:  # daily analogues older than the window
        old = (nb >= 0) & (o[:, None] - nb > max_days * 288); nb[old] = -1
    if freeze:
        fut = np.where(nb >= 0, nb + HMAX, 0); nb[(nb >= 0) & (s['part'][fut] == 2)] = -1
    return predict(m, B, o, nb, d)[:, [h - 1 for h in HORIZONS]]


def table(T, ref, others, ds_of, hs=(15, 30, 60, 90)):
    out = []
    for h in hs:
        a = T[(T.method == ref) & (T.h == h)].set_index('subj').rmse; res = []
        mu, lo, hi = boot_mean_ci(a.values, ds_of[a.index.values]); out.append(dict(method=ref, h=h, n=len(a), rmse=mu, lo=lo, hi=hi))
        for m in others:
            b = T[(T.method == m) & (T.h == h)].set_index('subj').rmse
            j = a.index.intersection(b.index); j = j[np.isfinite(a[j]) & np.isfinite(b[j])]
            if len(j) < 5: continue
            mu, lo, hi = boot_mean_ci(b[j].values, ds_of[j.values])
            r = dict(method=m, h=h, n=len(j), rmse=mu, lo=lo, hi=hi, ref_rmse=a[j].mean())
            r.update({f'pt_{k}': v for k, v in paired_test(a[j].values, b[j].values, ds_of[j.values]).items()}); res.append(r)
        if res:
            for r, p in zip(res, holm([r['pt_p_wilcoxon'] for r in res])): r['pt_p_holm'] = p
        out += res
    return pd.DataFrame(out)


s = load_series(); ds_of = s['subjects'].dataset.values

if what in ('mem28', 'all'):
    o = eval_subset(s); T = []
    for sd in SEEDS:
        for md, tag in ((None, 'full'), (28, 'mem28')):
            f = REV / f'pem_s{sd}_subset_{tag}.npz'
            if f.exists(): P = np.load(f)['P']
            else: P = run_pem(s, f'pem_s{sd}', o, 'evals_p2s', max_days=md); np.savez_compressed(f, o=o, P=P)
            t = subj_rmse(s, o, P); t['method'] = f'pem_s{sd}_{tag}'; T.append(t)
    T = pd.concat(T, ignore_index=True)
    for tag in ('full', 'mem28'):
        m = T[T.method.str.endswith('_' + tag)].groupby(['h', 'subj']).rmse.mean().reset_index(); m['method'] = f'pem_seedmean_{tag}'; T = pd.concat([T, m])
    K = read_kaggle_pp(ROOT / 'outputs' / 'kaggle' / 'gpu_pp.txt', 'subset'); T = pd.concat([T, K], ignore_index=True)
    R = table(T, 'pem_seedmean_mem28', ['pem_seedmean_full', 'timesfm_full', 'chronos2_full', 'timesfm_144_sub', 'chronos2_144_sub'], ds_of)
    R.to_csv(TAB / 'rev_mem28_subset.csv', index=False); print(R.round(3).to_string())

if what in ('frozen', 'all'):
    o = origins(s, 2, min_future=3); T = []
    for sd in SEEDS:
        f = REV / f'pem_s{sd}_frozen.npz'
        if f.exists(): P = np.load(f)['P']
        else: P = run_pem(s, f'pem_s{sd}', o, 'eval_p2_frozen', freeze=True); np.savez_compressed(f, o=o, P=P.astype(np.float32))
        t = subj_rmse(s, o, P); t['method'] = f'pem_s{sd}_frozen'; T.append(t)
        z = np.load(FIN / f'pem_s{sd}_testpred.npz'); t = subj_rmse(s, z['o'], z['P']); t['method'] = f'pem_s{sd}'; T.append(t)
    z = np.load(FIN / 'none_s42_ft4_testpred.npz'); t = subj_rmse(s, z['o'], z['P']); t['method'] = 'none_s42_ft4'; T.append(t)
    z = np.load(FIN / 'none_s42_testpred.npz'); t = subj_rmse(s, z['o'], z['P']); t['method'] = 'none_s42'; T.append(t)
    T = pd.concat(T, ignore_index=True)
    for tag in ('_frozen', ''):
        m = T[T.method.isin([f'pem_s{sd}{tag}' for sd in SEEDS])].groupby(['h', 'subj']).rmse.mean().reset_index(); m['method'] = f'pem_seedmean{tag}'; T = pd.concat([T, m])
    R = table(T, 'pem_s42_frozen', ['pem_s42', 'none_s42_ft4', 'none_s42'], ds_of)  # seed-matched (fine-tuning used seed 42)
    R2 = table(T, 'pem_seedmean_frozen', ['pem_seedmean'], ds_of)
    pd.concat([R, R2]).to_csv(TAB / 'rev_frozen_memory.csv', index=False); print(R.round(3).to_string()); print(R2.round(3).to_string())

if what in ('primary', 'all'):
    T = pd.read_csv(TAB / 'subjects_all_windows.csv')
    for m in ('pem', 'none'):
        x = T[T.method.isin([f'{m}_s{sd}' for sd in SEEDS])].groupby(['h', 'subj']).rmse.mean().reset_index(); x['method'] = f'{m}_seedmean'; T = pd.concat([T, x])
    comps = ['lstm_s42', 'chronos2_144', 'none_seedmean', 'none_s42_ft4', 'lgbm_mem', 'lgbm', 'ridge', 'persistence', 'knn']
    R = table(T, 'pem_seedmean', comps, ds_of); R['analysis'] = 'primary: seed mean'
    R2 = table(T, 'pem_s42', ['none_s42_ft4', 'none_s42', 'lstm_s42'], ds_of); R2['analysis'] = 'seed-matched (seed 42)'
    R3 = table(T, 'pem_ens', ['pem_seedmean'], ds_of); R3['analysis'] = 'ensemble vs seed mean'
    pd.concat([R, R2, R3]).to_csv(TAB / 'rev_primary_seedmean.csv', index=False)
    print(pd.concat([R, R2, R3]).round(4).to_string())

if what in ('subgroups', 'all'):
    T = pd.read_csv(TAB / 'subjects_all_windows.csv'); T = T[T.h.isin([30, 60])]
    W = T.pivot_table(index=['subj', 'h'], columns='method', values='rmse').reset_index()
    W['t1d'] = np.isin(ds_of[W.subj.values], list(T1D)); W['dataset'] = ds_of[W.subj.values]
    hd = pd.read_csv(TAB / 'history_days_by_participant.csv').set_index('idx').hist_days; W['hist_days'] = hd.reindex(W.subj.values).values
    rows = []
    for h in (30, 60):
        for grp, msk in (('T1D cohorts', W.t1d), ('other cohorts', ~W.t1d)):
            d = W[(W.h == h) & msk]
            for comp in ('none_ens', 'lstm_s42', 'none_s42_ft4', 'chronos2_144'):
                j = d[['pem_ens', comp]].dropna()
                pt = paired_test(j['pem_ens'].values, j[comp].values, d.loc[j.index, 'dataset'].values)
                rows.append(dict(h=h, group=grp, n=len(j), comparator=comp, pem=j['pem_ens'].mean(), comp=j[comp].mean(), **pt))
    G = pd.DataFrame(rows); G.to_csv(TAB / 'rev_subgroups_t1d.csv', index=False); print(G.round(3).to_string())
    from scipy.stats import spearmanr
    d = W[W.h == 30].dropna(subset=['pem_ens', 'none_ens']); gain = d.none_ens - d.pem_ens
    bins = pd.cut(d.hist_days, [0, 7, 14, 28, 56, 1e4], labels=['<7 d', '7-14 d', '14-28 d', '28-56 d', '>56 d'])
    H = pd.DataFrame({'bin': bins, 'gain': gain, 'rel': gain / d.none_ens}).groupby('bin', observed=True).agg(n=('gain', 'size'), gain=('gain', 'mean'), rel_gain=('rel', 'mean'))
    r = spearmanr(d.hist_days, gain); H['spearman_rho'] = r.statistic; H['spearman_p'] = r.pvalue
    H.to_csv(TAB / 'rev_gain_vs_history.csv'); print(H.round(3).to_string())

if what in ('hypo', 'all'):
    o_all = origins(s, 2, min_future=3)
    preds = {}
    for m in ('pem', 'none'):
        Ps = [np.load(FIN / f'{m}_s{sd}_testpred.npz') for sd in SEEDS]; preds[f'{m}_ens'] = (Ps[0]['o'], np.mean([p['P'] for p in Ps], 0), range(4))
    z = np.load(FIN / 'none_s42_ft4_testpred.npz'); preds['none_s42_ft4'] = (z['o'], z['P'], range(4))
    for b in ('persistence', 'lgbm', 'lgbm_mem'):
        z = np.load(ROOT / 'outputs' / 'baselines' / f'{b}_p2.npz'); preds[b] = (z['o'], z['P'], [h - 1 for h in HORIZONS])
    rows = []
    for name, (o, P, cols) in preds.items():
        for j, h in zip(cols, HORIZONS):
            if h not in (6, 12): continue
            ok = (s['pos'][o] + h <= s['seglen'][o] - 1) & np.isfinite(P[:, j])
            y, p, sb = s['g'][o[ok] + h], P[ok, j], s['subj'][o[ok]]
            ev, al = y < 70, p < 70; tp = (ev & al).sum()
            ard = pd.DataFrame({'s': sb, 'a': np.abs(p - y) / y * 100}).groupby('s').a.mean()
            rows.append(dict(method=name, h=h * 5, n_events=int(ev.sum()), sensitivity=tp / max(ev.sum(), 1) * 100,
                             ppv=tp / max(al.sum(), 1) * 100, f1=2 * tp / max(ev.sum() + al.sum(), 1) * 100, mard=ard.mean()))
    D = pd.DataFrame(rows); D.to_csv(TAB / 'rev_hypo_events.csv', index=False); print(D.round(2).to_string())

if what in ('published', 'all'):
    pub = pd.read_csv(TAB / 'published_glucofmbench_30min.csv', comment='#').set_index('dataset')
    own = pd.read_csv(TAB / 'per_dataset_30min.csv').set_index('dataset')
    n = pd.Series(ds_of).value_counts(); T = pd.read_csv(TAB / 'subjects_all_windows.csv'); T = T[(T.h == 30) & (T.method == 'pem_ens')]
    n30 = pd.Series(ds_of[T.subj.values]).value_counts()
    full = ['lstm_full_pub', 'chronos2_full_pub', 'timesfm_full_pub']; allc = full + ['timesfm_zs_pub', 'chronos2_zs_pub']
    P = pub.loc[own.index.drop('Overall')].copy(); P['n30'] = n30.reindex(P.index)
    P['best_pub'] = P[allc].min(1); P['best_pub_method'] = P[allc].idxmin(1)
    P['pem_ens'] = own.pem_ens; P['pem_seedmean'] = own[['pem_s42', 'pem_s123', 'pem_s2026']].mean(1); P['lstm_s42_ours'] = own.lstm_s42
    w = P.n30 / P.n30.sum()
    pooled = {c: float((P[c] * w).sum()) for c in allc + ['best_pub', 'pem_ens', 'pem_seedmean', 'lstm_s42_ours', 'persistence_pub']}
    P.loc['Pooled (participant-weighted)'] = pd.Series(pooled)
    P.to_csv(TAB / 'rev_published_pooled.csv'); print(P.round(2).to_string())

if what in ('ablation3', 'all'):
    # component ablations with 3 seeds: seed-matched differences (ablation_s - pem_s), averaged over seeds per participant
    ABL = ROOT / 'outputs' / 'ablation'; T = {}
    def load(path):
        z = np.load(path); return subj_rmse(s, z['o'], z['P']).set_index(['h', 'subj']).rmse
    for sd in SEEDS:
        T[('pem', sd)] = load(FIN / f'pem_s{sd}_testpred.npz'); T[('none', sd)] = load(FIN / f'none_s{sd}_testpred.npz')
        for n in ('nodaily', 'nokey2', 'noankey', 'notod', 'popmem'):
            f = ABL / (f'abl_{n}_testpred.npz' if sd == 42 else f'abl_{n}_s{sd}_testpred.npz')
            if f.exists(): T[(n, sd)] = load(f)
    rows = []
    for n, ref in [('nodaily', 'pem'), ('nokey2', 'pem'), ('noankey', 'pem'), ('notod', 'pem'), ('popmem', 'pem'), ('popmem', 'nodaily'), ('none', 'pem')]:
        sds = [sd for sd in SEEDS if (n, sd) in T and (ref, sd) in T]
        if not sds: continue
        for h in (15, 30, 60, 90):
            per_seed = [(T[(n, sd)].loc[h] - T[(ref, sd)].loc[h]) for sd in sds]
            D = pd.concat(per_seed, axis=1).dropna(); dm = D.mean(1)
            a = pd.concat([T[(n, sd)].loc[h] for sd in sds], axis=1).loc[D.index].mean(1)
            b = pd.concat([T[(ref, sd)].loc[h] for sd in sds], axis=1).loc[D.index].mean(1)
            pt = paired_test(a.values, b.values, ds_of[D.index.values])
            rows.append(dict(ablation=n, reference=ref, h=h, seeds=len(sds), n=len(D), rmse=a.mean(), ref_rmse=b.mean(), diff=pt['diff'],
                             lo=pt['lo'], hi=pt['hi'], p=pt['p_wilcoxon'], per_seed_diff=';'.join(f'{x.mean():+.3f}' for x in per_seed)))
    A = pd.DataFrame(rows)
    for h in A.h.unique():
        m = (A.h == h) & (A.reference == 'pem') & (A.ablation != 'none'); A.loc[m, 'p_holm'] = holm(A.loc[m, 'p'].values)
    A.to_csv(TAB / 'rev_ablation_3seeds.csv', index=False); print(A.round(3).to_string())

if what in ('tod', 'all'):
    rows = []
    for D in np.unique(ds_of):
        ii = np.where(np.isin(s['subj'], np.where(ds_of == D)[0]))[0]
        ii = ii[(s['pos'][ii] >= 3) ]
        rise = s['g'][ii] - s['g'][ii - 3]; hr = (s['tod'][ii] * 24).astype(int)
        mr = pd.Series(rise).groupby(hr).mean(); lv = pd.Series(s['g'][ii]).groupby(hr).mean()
        rows.append(dict(dataset=D, hour_max_rise=int(mr.idxmax()), hour_min_level=int(lv.idxmin()), hour_max_level=int(lv.idxmax())))
    D = pd.DataFrame(rows); D.to_csv(TAB / 'rev_tod_check.csv', index=False); print(D.to_string())

if what in ('lstmconv', 'all'):
    # LSTM replica retrained to convergence (30 min, seed 123, <=200 epochs, patience 15) vs PEM and the 30-epoch replica
    z = np.load(ROOT / 'outputs' / 'baselines' / 'lstm_h6_s123_testpred.npz'); o, P = z['o'], z['P'].astype(float)
    ok = (s['pos'][o] + 6 <= s['seglen'][o] - 1) & np.isfinite(P)
    d = per_subject(s['subj'][o[ok]], s['g'][o[ok] + 6], P[ok])
    T = pd.read_csv(TAB / 'subjects_all_windows.csv'); T = T[T.h == 30]
    x = T[T.method.isin([f'pem_s{sd}' for sd in SEEDS])].groupby(['h', 'subj']).rmse.mean().reset_index(); x['method'] = 'pem_seedmean'
    T = pd.concat([T, x, pd.DataFrame({'h': 30, 'subj': d.index, 'rmse': d.rmse.values, 'method': 'lstm_conv_s123'})], ignore_index=True)
    R = table(T, 'pem_seedmean', ['lstm_conv_s123', 'lstm_s42'], ds_of, hs=(30,)); R['analysis'] = 'PEM seed mean vs LSTM'
    R2 = table(T, 'pem_s123', ['lstm_conv_s123'], ds_of, hs=(30,)); R2['analysis'] = 'seed-matched (seed 123)'
    R3 = table(T, 'lstm_conv_s123', ['lstm_s42'], ds_of, hs=(30,)); R3['analysis'] = 'converged vs 30-epoch replica'
    pub = pd.read_csv(TAB / 'rev_published_pooled.csv').set_index('dataset')
    L = T[T.method == 'lstm_conv_s123'].assign(dataset=lambda q: ds_of[q.subj.values]).groupby('dataset').rmse.mean()
    P2 = pub.drop('Pooled (participant-weighted)')[['n30', 'lstm_full_pub', 'lstm_s42_ours', 'pem_seedmean']].copy(); P2['lstm_conv_ours'] = L.reindex(P2.index)
    w = P2.n30 / P2.n30.sum(); P2.loc['Pooled (participant-weighted)'] = (P2.mul(w, axis=0)).sum(); P2.loc['Pooled (participant-weighted)', 'n30'] = np.nan
    hist = json.load(open(ROOT / 'outputs' / 'baselines' / 'lstm_h6_s123.json'))['hist']
    P2['best_epoch'] = int(np.argmin([r[1] for r in hist])); P2['epochs_run'] = len(hist)
    pd.concat([R, R2, R3]).to_csv(TAB / 'rev_lstm_converged.csv', index=False); P2.to_csv(TAB / 'rev_lstm_converged_by_dataset.csv')
    print(pd.concat([R, R2, R3]).round(3).to_string()); print(P2.round(2).to_string())
