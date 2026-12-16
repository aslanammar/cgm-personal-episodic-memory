"""Deployment-style latency of PEM on one CPU thread: memory keys are maintained incrementally (precomputed once per
participant), each forecast = key of the new window + distances to the stored keys + top-k + network forward.
Reports the median participant and the participant with the largest memory."""
import sys, json, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
torch.set_num_threads(1)
from cgm_lib import ROOT
from cgm_mem import load_series, origins, episode_index, key_features
from cgm_train import PEM, Batcher, mem_bounds, daily_analogues, HMAX

s = load_series(); cfg = json.load(open(ROOT / 'outputs' / 'final' / 'pem_s42.json'))['cfg']
m = PEM(cfg['ctx_len'], cfg['K'], cfg['hid'], True, cfg['drop'], cfg['an_key'], len(mem_bounds(cfg)))
m.load_state_dict(torch.load(ROOT / 'outputs' / 'final' / 'pem_s42.pt')); m.eval(); B = Batcher(s, cfg['ctx_len'], cfg['an_key'], mem_bounds(cfg))
o = origins(s, 2, min_future=3); cnt = np.bincount(s['subj'])
part_ids = np.unique(s['subj'][o]); sizes = cnt[part_ids]
cases = {'median': part_ids[np.argsort(sizes)[len(sizes) // 2]], 'largest': part_ids[np.argmax(sizes)]}
res = {}
for label, si in cases.items():
    q = o[s['subj'][o] == si]; q = q[np.linspace(0, len(q) - 1, 100).astype(int)]
    mem = {}
    for kn, kc, K in (('k1', cfg['key'], cfg['K']), ('k2', cfg['key2'], cfg['K2'])):
        e = episode_index(s, kc['keylen']); e = e[s['subj'][e] == si]
        mem[kn] = (e, torch.from_numpy(key_features(s, e, kc)), kc, K)
    t0 = time.perf_counter()
    for x in q:
        nbs, ds = [], []
        for kn in ('k1', 'k2'):
            e, Mk, kc, K = mem[kn]; L = int(np.searchsorted(e + HMAX, x, side='right'))
            qk = torch.from_numpy(key_features(s, np.array([x]), kc))
            dd = ((Mk[:L] - qk) ** 2).sum(1); k = min(K, L); v, ix = torch.topk(dd, k, largest=False)
            nb = np.full(K, -1, np.int32); dv = np.zeros(K, np.float32); nb[:k] = e[ix.numpy()]; dv[:k] = v.numpy()
            nbs.append(nb); ds.append(dv)
        n3, d3 = daily_analogues(s, np.array([x]), cfg)
        nb = np.concatenate(nbs + [n3[0]])[None]; dd = np.concatenate(ds + [d3[0]])[None]
        with torch.no_grad(): xc, an, am = B(np.array([x]), nb, dd); m(xc, an, am)
    ms = (time.perf_counter() - t0) / len(q) * 1000
    res[label] = dict(participant=int(si), memory_days=float(cnt[si] / 288), ms_per_forecast=ms)
    print(label, res[label])
json.dump(res, open(ROOT / 'outputs' / 'tables' / 'latency.json', 'w'), indent=1)
