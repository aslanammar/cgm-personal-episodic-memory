"""Explainability of PEM: attention over retrieved analogues.
Outputs outputs/xai/attention.npz with (i) attention mass per analogue set for every test window,
(ii) attention vs analogue age, (iii) a few worked examples (context, truth, forecast, analogue futures, weights).
usage: py notebooks/cgm_xai.py [run=pem_s42] [out_dir=final]"""
import sys, os, json
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
torch.set_num_threads(int(os.environ.get('CGM_THREADS', 4)))
from cgm_lib import ROOT
from cgm_mem import load_series, origins
from cgm_train import PEM, Batcher, mem_for, mem_bounds, SC, HMAX

run = sys.argv[1] if len(sys.argv) > 1 else 'pem_s42'; od = sys.argv[2] if len(sys.argv) > 2 else 'final'
cfg = json.load(open(ROOT / 'outputs' / od / f'{run}.json'))['cfg']
s = load_series(); B = Batcher(s, cfg['ctx_len'], cfg['an_key'], mem_bounds(cfg))
m = PEM(cfg['ctx_len'], cfg['K'], cfg['hid'], True, cfg['drop'], cfg['an_key'], len(mem_bounds(cfg)))
m.load_state_dict(torch.load(ROOT / 'outputs' / od / f'{run}.pt')); m.eval()
o = origins(s, 2, min_future=18)
nb, d = mem_for(s, o, cfg, 'xai_p2')
bounds = [0] + mem_bounds(cfg) + [nb.shape[1]]
W = np.zeros(nb.shape, np.float32); P = np.zeros((len(o), HMAX), np.float32)
with torch.no_grad():
    for i in range(0, len(o), 4096):
        sl = slice(i, i + 4096)
        xc, an, am = B(o[sl], nb[sl], d[sl])
        h = m.ctx(xc); p = m.phi(an)
        sc = m.att_v(torch.tanh(p + m.att_q(h)[:, None, :])).squeeze(-1).masked_fill(~am, -1e4)
        w = torch.softmax(sc, 1) * am; w = w / w.sum(1, keepdim=True).clamp_min(1e-6)
        W[sl] = w.numpy(); P[sl] = m(xc, an, am).numpy() * SC + s['g'][o[sl]][:, None]
mass = np.stack([W[:, a:b].sum(1) for a, b in zip(bounds[:-1], bounds[1:])], 1)
age = np.where(nb >= 0, (o[:, None] - nb) / 288.0, np.nan)
# attention-weighted mean age and fraction of mass on episodes < 1 day old
wage = np.nansum(W * np.nan_to_num(age), 1)
recent = (W * (np.nan_to_num(age, nan=99) < 1)).sum(1)
ds = s['subjects'].dataset.values[s['subj'][o]]
out = ROOT / 'outputs' / 'xai'; out.mkdir(parents=True, exist_ok=True)
# worked examples: largest 60-min improvement of PEM over persistence among post-rise windows, one per dataset
g = s['g']; err_pem = np.abs(P[:, 11] - g[o + 12]); err_per = np.abs(g[o] - g[o + 12])
rng = np.random.default_rng(1); ex = []
for D in np.unique(ds):
    ix = np.where((ds == D) & (err_per > 30))[0]
    if len(ix): ex.append(ix[np.argmax(err_per[ix] - err_pem[ix])])
ex = np.array(ex)
fo = np.arange(1, HMAX + 1)
np.savez_compressed(out / 'attention.npz', o=o, mass=mass, wage=wage, recent=recent, ds=ds,
                    ex_o=o[ex], ex_ctx=g[o[ex][:, None] + np.arange(-143, 1)], ex_true=g[o[ex][:, None] + fo], ex_pred=P[ex],
                    ex_nb=nb[ex], ex_w=W[ex], ex_fut=np.where(nb[ex][..., None] >= 0, g[np.maximum(nb[ex], 0)[..., None] + fo] - g[np.maximum(nb[ex], 0)][..., None], np.nan),
                    ex_age=age[ex], bounds=np.array(bounds))
print('mass per set (2h,6h,daily):', mass.mean(0).round(3), 'weighted age (d):', np.nanmean(wage).round(2), 'mass <1 d:', recent.mean().round(3))
for D in np.unique(ds):
    k = ds == D; print(D, mass[k].mean(0).round(3), round(float(np.nanmean(wage[k])), 2))
