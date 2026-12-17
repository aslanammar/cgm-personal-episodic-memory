# %% [markdown]
# # CGM forecasting — GPU comparators
# Benchmark LSTM replica (Martinsson et al., GlucoFM-Bench configuration; 4 horizons, seed 42, ≤30 epochs, patience 6
# because of the GPU quota — the original plan of 3 seeds × 40 epochs was not run) and zero-shot
# Chronos-2 / TimesFM-2.5 (12-h context on every test window; full personal history on a fixed subset), on exactly the
# windows used by the local study code. Results are printed as compact CSV between @@BEGIN/@@END markers.

# %%
import subprocess, sys, os, glob, shutil, time
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'chronos-forecasting>=2.0', 'timesfm[torch]'], check=False)
W = os.environ.get('CGM_W', '/kaggle/working')
os.makedirs(f'{W}/notebooks', exist_ok=True); os.makedirs(f'{W}/data/proc', exist_ok=True)
for f in ['series.npz', 'subjects.csv', 'series_ucht.npz', 'subjects_ucht.csv']:
    src = glob.glob(f'/kaggle/input/**/{f}', recursive=True)[0]; shutil.copy(src, f'{W}/data/proc/{f}')
print(os.listdir(f'{W}/data/proc'))

# %%
LIBS_PLACEHOLDER = None

# %%
def launch(cmds, gpu, log):
    env = dict(os.environ, CGM_DEVICE='cuda', CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1', CGM_THREADS='2',
               CGM_BS='1024', CGM_BS_FULL='16')
    script = ' ; '.join(cmds)  # continue with the next job if one fails
    return subprocess.Popen(['bash', '-c', script], cwd=W, env=env, stdout=open(log, 'w'), stderr=subprocess.STDOUT)

py = sys.executable
lstm = lambda h, sd: f'{py} notebooks/cgm_lstm.py {h} 30 6 {sd} 1'
tsfm = lambda m, c, w, tag='': f'{py} notebooks/cgm_tsfm.py {m} {c} {w} 2 2 {tag}'
t0 = time.time()
# GPU quota is limited: LSTM one seed (primary horizon first); TSFMs on the fixed subset (+ external cohort), then the
# 12-h Chronos-2 run on all test windows if time remains.
p0 = launch([lstm(h, 42) for h in (6, 12, 3, 18)], 0, f'{W}/log_gpu0.txt')
p1 = launch([tsfm('timesfm', '144', 'subset'), tsfm('chronos2', '144', 'subset'), tsfm('chronos2', 'full', 'subset'),
             tsfm('timesfm', 'full', 'subset'), tsfm('chronos2', '144', 'all', 'ucht'), tsfm('chronos2', 'full', 'all', 'ucht'),
             tsfm('timesfm', '144', 'all', 'ucht'), tsfm('timesfm', 'full', 'all', 'ucht'), tsfm('chronos2', '144', 'all')],
            1, f'{W}/log_gpu1.txt')
while p0.poll() is None or p1.poll() is None:
    time.sleep(60)
    if time.time() - t0 > 70 * 60:  # GPU quota guard: stop and report what exists
        for p in (p0, p1):
            if p.poll() is None: p.kill()
        print('TIME GUARD: killed'); break
    print(f'{(time.time()-t0)/60:.0f} min |', open(f'{W}/log_gpu0.txt').read()[-160:].replace('\n', ' '), '|',
          open(f'{W}/log_gpu1.txt').read()[-160:].replace('\n', ' '), flush=True)
print('exit codes', p0.returncode, p1.returncode)

# %%
import numpy as np, json, os, sys
W = os.environ.get('CGM_W', '/kaggle/working')
sys.path.insert(0, f'{W}/notebooks')
from cgm_mem import load_series, origins, eval_subset
from cgm_metrics import per_subject, clarke_zones, time_lag
HS = (3, 6, 12, 18)


def collect(tag=''):
    """returns dict method -> (o, P[n,18-or-4 mapped]) for the series `tag`."""
    s = load_series(tag); res = {}
    B = f'{W}/outputs'
    for m in ('chronos2', 'timesfm'):
        combos = (('144', 'all'), ('144', 'subset'), ('full', 'subset')) if not tag else (('144', 'all'), ('full', 'all'))
        for c, w in combos:
            f = f'{B}/tsfm/{m}_{c}_{w}_p2{tag}.npz'
            if os.path.exists(f):
                z = np.load(f); res[f'{m}_{c}' + ('_sub' if (w == 'subset' and c == '144') else '')] = (z['o'], {h: z['P'][:, h - 1] for h in HS})
    for sd in (42, 123, 2026):
        d = {}
        for h in HS:
            f = f'{B}/baselines/lstm_h{h}_s{sd}_' + ('ucht.npz' if tag else 'testpred.npz')
            if os.path.exists(f): z = np.load(f); d[h] = dict(zip(z['o'].tolist(), z['P']))
        if len(d) == 4:
            o = origins(s, 2, min_future=3)
            res[f'lstm_s{sd}'] = (o, {h: np.array([d[h].get(int(x), np.nan) for x in o], np.float32) for h in HS})
    ls = [k for k in res if k.startswith('lstm_s')]
    if ls:
        o = res[ls[0]][0]; res['lstm_ens'] = (o, {h: np.mean([res[k][1][h] for k in ls], 0) for h in HS})
    return s, res


def report(tag=''):
    s, res = collect(tag); g = s['g']
    sub = set(eval_subset(s).tolist()) if not tag else None
    rows, pp = [], []
    subj_all = sorted(set(s['subj'][origins(s, 2, min_future=3)].tolist()))
    subj_sub = sorted(set(s['subj'][np.array(sorted(sub))].tolist())) if sub else []
    for k, (o, P) in res.items():
        for setname in (['all', 'subset'] if not tag else ['all']):
            if setname == 'subset':
                keep = np.array([x in sub for x in o.tolist()])
            else:
                keep = np.ones(len(o), bool)
            if setname == 'all' and (k.endswith('_full') or k.endswith('_sub')) and not tag: continue
            for h in HS:
                ok = keep & (s['pos'][o] + h <= s['seglen'][o] - 1) & np.isfinite(P[h])
                y, p, sb = g[o[ok] + h], P[h][ok], s['subj'][o[ok]]
                d = per_subject(sb, y, p)
                z = clarke_zones(y, p)
                strata = {}
                for nm, msk in (('hypo', y < 70), ('in', (y >= 70) & (y <= 180)), ('hyper', y > 180)):
                    dd = per_subject(sb, y, p, msk); strata[nm] = dd.rmse.mean() if len(dd) else np.nan
                lag = time_lag(o[ok], h, p, g, s['seg'])
                rows.append(f"{k},{setname},{h*5},{d.rmse.mean():.3f},{d.rmse.std():.3f},{d.mae.mean():.3f},{len(d)},"
                            f"{strata['hypo']:.2f},{strata['in']:.2f},{strata['hyper']:.2f},{np.mean(z=='A')*100:.2f},"
                            f"{np.mean(np.isin(z,['A','B']))*100:.2f},{lag*5}")
                vals = d.rmse.reindex(subj_all if setname == 'all' else subj_sub).values
                pp.append(f"{k}|{setname}|{h*5}|" + ','.join('' if not np.isfinite(v) else str(int(round(v * 10))) for v in vals))
    print(f'@@BEGIN summary{tag}'); print('method,set,h,rmse,rmse_sd,mae,n_subj,rmse_hypo,rmse_in,rmse_hyper,clarkeA,clarkeAB,lag_min')
    print('\n'.join(rows)); print('@@END')
    print(f'@@BEGIN pp{tag}'); print('subjects_all|' + ','.join(map(str, subj_all))); print('subjects_subset|' + ','.join(map(str, subj_sub))); print('\n'.join(pp)); print('@@END')


report('')
report('ucht')

# %%
for sd in (42, 123, 2026):
    for h in HS:
        f = f'{W}/outputs/baselines/lstm_h{h}_s{sd}.json'
        if os.path.exists(f):
            r = json.load(open(f)); print('LSTMLOG', sd, h, round(r['best_val'], 3), round(r.get('test', np.nan), 3), len(r['hist']))
