"""Extended analyses: external UCHTT1DM, leave-one-dataset-out, history-length ablation, component ablations, latency.
usage: py notebooks/cgm_analysis_ext.py [ucht|lodo|history|ablation|latency|all]"""
import sys, os, json, time
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
torch.set_num_threads(int(os.environ.get('CGM_THREADS', 4)))
from cgm_lib import ROOT, HORIZONS
from cgm_mem import load_series, origins
from cgm_metrics import per_subject, boot_mean_ci, paired_test, holm
from cgm_eval import apply
from cgm_analysis import read_kaggle_pp

TAB = ROOT / 'outputs' / 'tables'; TAB.mkdir(parents=True, exist_ok=True)
SEEDS = (42, 123, 2026)
what = sys.argv[1] if len(sys.argv) > 1 else 'all'


def subj_rmse(s, o, P, cols=None):
    rows = []
    for j, h in enumerate(HORIZONS):
        c = (h - 1) if cols is None else cols[j]
        ok = (s['pos'][o] + h <= s['seglen'][o] - 1) & np.isfinite(P[:, c])
        d = per_subject(s['subj'][o[ok]], s['g'][o[ok] + h], P[ok, c])
        rows.append(pd.DataFrame({'h': h * 5, 'subj': d.index, 'rmse': d.rmse.values, 'mae': d.mae.values}))
    return pd.concat(rows)


def table(T, ref, strata=None):
    out = []
    for m in T.method.unique():
        for h in sorted(T.h.unique()):
            d = T[(T.method == m) & (T.h == h)].dropna(subset=['rmse'])
            mu, lo, hi = boot_mean_ci(d.rmse.values, None if strata is None else strata[d.subj.values])
            r = dict(method=m, h=h, n=len(d), rmse=mu, lo=lo, hi=hi)
            if m != ref:
                a = T[(T.method == ref) & (T.h == h)].set_index('subj').rmse; b = d.set_index('subj').rmse
                j = a.index.intersection(b.index)
                if len(j) >= 5:
                    pt = paired_test(a[j].values, b[j].values); r.update(diff_vs_ref=pt['diff'], d_lo=pt['lo'], d_hi=pt['hi'], p=pt['p_wilcoxon'])
            out.append(r)
    return pd.DataFrame(out)


if what in ('ucht', 'all'):
    s = load_series('ucht'); T = []
    for mname in ('pem', 'none'):
        Ps = []
        for sd in SEEDS:
            o, P, ev = apply('final', f'{mname}_s{sd}', 'ucht', 2, s=s); Ps.append(P)
            t = subj_rmse(s, o, P); t['method'] = f'{mname}_s{sd}'; T.append(t)
        t = subj_rmse(s, o, np.mean(Ps, 0)); t['method'] = f'{mname}_ens'; T.append(t)
    K = read_kaggle_pp(ROOT / 'outputs' / 'kaggle' / 'gpu_pp_ucht.txt', 'all')
    T = pd.concat(T + ([K] if len(K) else []), ignore_index=True)
    # persistence
    o = origins(s, 2, min_future=3); t = subj_rmse(s, o, np.repeat(s['g'][o][:, None], 18, 1)); t['method'] = 'persistence'
    T = pd.concat([T, t], ignore_index=True)
    grp = s['subjects'].set_index('idx').group if 'group' in s['subjects'] else None
    R = table(T, 'pem_ens'); R.to_csv(TAB / 'external_ucht.csv', index=False); print(R.round(3).to_string())
    T.to_csv(TAB / 'external_ucht_subjects.csv', index=False)

if what in ('lodo', 'all'):
    s = load_series(); ds = s['subjects'].dataset.values; rows = []; Tall = []
    for f in sorted((ROOT / 'outputs' / 'lodo').glob('lodo_*_testpred.npz')):
        name = f.stem.replace('_testpred', ''); cfg = json.load(open(f.with_name(name + '.json')))['cfg']
        held = cfg['exclude_datasets'][0]; z = np.load(f); o, P = z['o'], z['P']
        keep = ds[s['subj'][o]] == held
        t = subj_rmse(s, o[keep], P[keep], cols=range(4)); t['method'] = 'lodo_' + ('pem' if '_pem_' in name else 'none'); t['held'] = held
        Tall.append(t)
    if Tall:
        T = pd.concat(Tall, ignore_index=True)
        # in-distribution references for the same participants
        for mname in ('pem', 'none'):
            Ps = [np.load(ROOT / 'outputs' / 'final' / f'{mname}_s{sd}_testpred.npz') for sd in SEEDS if (ROOT / 'outputs' / 'final' / f'{mname}_s{sd}_testpred.npz').exists()]
            if Ps:
                o = Ps[0]['o']; P = np.mean([p['P'] for p in Ps], 0)
                t = subj_rmse(s, o, P, cols=range(4)); t['method'] = f'{mname}_ens_indist'; t['held'] = ds[t.subj.values]; T = pd.concat([T, t])
        T.to_csv(TAB / 'lodo_subjects.csv', index=False)
        piv = T.groupby(['held', 'method', 'h']).rmse.mean().unstack(['method']).round(2); piv.to_csv(TAB / 'lodo_by_dataset.csv'); print(piv.to_string())
        R = table(T[T.method.isin(['lodo_pem', 'lodo_none', 'pem_ens_indist', 'none_ens_indist'])], 'lodo_pem', ds)
        R.to_csv(TAB / 'lodo_overall.csv', index=False); print(R.round(3).to_string())

if what in ('history', 'all'):
    s = load_series(); rows = []
    for days in (0.5, 1, 3, 7, 14, None):
        o, P, ev = apply('final', 'pem_s42', '', 2, max_days=days, s=s)
        rows.append({'max_days': 'all' if days is None else days, **{f'rmse_{h*5}': v for h, v in ev.items()}})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(TAB / 'history_length.csv', index=False)
    # available history per participant (days of training portion) for stratified gain
    sub = s['subjects']; sub['hist_days'] = sub.n_train / 288.0; sub[['idx', 'dataset', 'hist_days']].to_csv(TAB / 'history_days_by_participant.csv', index=False)

if what in ('ablation', 'all'):
    s = load_series(); o_all = origins(s, 2, min_future=3); T = []
    def add(path, name, cols):
        if not Path(path).exists(): return
        z = np.load(path); t = subj_rmse(s, z['o'], z['P'], cols=cols); t['method'] = name; T.append(t)
    add(ROOT / 'outputs' / 'final' / 'pem_s42_testpred.npz', 'PEM (full)', range(4))
    add(ROOT / 'outputs' / 'final' / 'none_s42_testpred.npz', 'no memory', range(4))
    for n in ('nodaily', 'nokey2', 'noankey', 'notod', 'popmem'):
        add(ROOT / 'outputs' / 'ablation' / f'abl_{n}_testpred.npz', n, range(4))
    add(ROOT / 'outputs' / 'baselines' / 'knn_p2.npz', 'analogue mean only', [h - 1 for h in HORIZONS])
    if T:
        T = pd.concat(T, ignore_index=True); R = table(T, 'PEM (full)', s['subjects'].dataset.values)
        R.to_csv(TAB / 'ablation.csv', index=False); print(R.round(3).to_string())

if what in ('latency', 'all'):
    s = load_series(); from cgm_train import PEM, Batcher, mem_for, mem_bounds
    cfg = json.load(open(ROOT / 'outputs' / 'final' / 'pem_s42.json'))['cfg']
    torch.set_num_threads(1)
    m = PEM(cfg['ctx_len'], cfg['K'], cfg['hid'], True, cfg['drop'], cfg['an_key'], len(mem_bounds(cfg)))
    m.load_state_dict(torch.load(ROOT / 'outputs' / 'final' / 'pem_s42.pt')); m.eval(); B = Batcher(s, cfg['ctx_len'], cfg['an_key'], mem_bounds(cfg))
    o = origins(s, 2, min_future=3)
    # participant with the largest memory (worst case)
    sub = s['subj'][o]; big = np.bincount(s['subj']).argmax(); ob = o[sub == big]
    rng = np.random.default_rng(0); q = np.sort(rng.choice(ob, 200, replace=False))
    from cgm_mem import knn_personal
    from cgm_train import daily_analogues
    import numpy as _np
    t0 = time.time()
    for x in q:
        oo = _np.array([x])
        n1, d1 = knn_personal(s, oo, cfg['key'], K=cfg['K']); n2, d2 = knn_personal(s, oo, cfg['key2'], K=cfg['K2'])
        n3, d3 = daily_analogues(s, oo, cfg)
        nb = _np.concatenate([n1, n2, n3], 1); dd = _np.concatenate([d1, d2, d3], 1)
        with torch.no_grad(): xc, an, am = B(oo, nb, dd); m(xc, an, am)
    per = (time.time() - t0) / len(q) * 1000
    mem_size = int(((s['subj'] == big)).sum())
    print(f'latency per forecast (1 CPU thread, memory {mem_size} points ~{mem_size/288:.0f} d): {per:.1f} ms')
    json.dump({'ms_per_forecast_1thread': per, 'memory_points': mem_size, 'participant': int(big)}, open(TAB / 'latency.json', 'w'))
