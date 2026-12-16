"""Train / evaluate the Personal Episodic Memory forecaster (PEM) and its no-memory ablation.

usage: py notebooks/cgm_train.py '<json config>'
config keys (defaults in DEFAULT): name, mem ('personal'|'population'|'none'), K, key{...}, stride, epochs, lr, bs,
  hid, seed, test (bool: also predict the test partition), train_parts (partitions used for fitting),
  exclude_datasets (list: datasets removed from fitting, for leave-one-dataset-out), max_hist_days (memory horizon)
"""
from __future__ import annotations
import sys, json, time, hashlib
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cgm_lib import ROOT, CTX, HORIZONS
from cgm_mem import load_series, origins, knn_personal, HMAX

import os; torch.set_num_threads(int(os.environ.get("CGM_THREADS", 8)))
CACHE = ROOT / 'data' / 'cache'; CACHE.mkdir(parents=True, exist_ok=True)
DEFAULT = dict(name='dev', mem='personal', K=32, key=dict(keylen=24, w_shape=1, w_level=1, w_tod=0.5, w_slope=1),
               stride=2, epochs=8, lr=1e-3, wd=1e-4, bs=512, hid=256, seed=42, test=False, exclude_datasets=[],
               max_hist_days=None, drop=0.1, out='dev', ctx_len=CTX, an_key=0, bal=0.0)
SC = 50.0


def knn_cached(s, o, cfg, tag):
    h = hashlib.md5(json.dumps([cfg['key'], cfg['K'], cfg['mem'], int(o[0]), int(o[-1]), len(o)], sort_keys=True).encode()).hexdigest()[:10]
    f = CACHE / f'knn_{tag}_{h}.npz'
    if f.exists():
        z = np.load(f); return z['nbr'], z['dist']
    t = time.time(); nbr, dist = knn_personal(s, o, cfg['key'], K=cfg['K'], pool=cfg['mem'])
    np.savez(f, nbr=nbr, dist=dist.astype(np.float16)); print(f'  knn {tag}: {len(o)} queries {time.time()-t:.0f}s', flush=True)
    return nbr, dist.astype(np.float16)


def mem_for(s, o, cfg, tag):
    """Personal memory for origins o; with cfg['key2'] a second analogue set (other key scale) is appended."""
    nb, d = knn_cached(s, o, cfg, tag)
    if cfg.get('key2'):
        c2 = {**cfg, 'key': cfg['key2'], 'K': cfg.get('K2', cfg['K'])}
        nb2, d2 = knn_cached(s, o, c2, tag)
        nb, d = np.concatenate([nb, nb2], 1), np.concatenate([d, d2], 1)
    if cfg.get('daily'):
        nb3, d3 = daily_analogues(s, o, cfg)
        nb, d = np.concatenate([nb, nb3], 1), np.concatenate([d, d3.astype(d.dtype)], 1)
    return nb, d


def daily_analogues(s, o, cfg):
    """Same clock time on each of the previous cfg['daily'] days (behavioural periodicity): episode e = o - 288 k,
    kept if same participant, same time of day (+-10 min) and a valid key/future window; distance = key distance."""
    from cgm_mem import key_features
    nd = cfg['daily']; kl = max(cfg['key']['keylen'], cfg.get('an_key', 0))
    nb = np.full((len(o), nd), -1, np.int64)
    for k in range(1, nd + 1):
        e = o - 288 * k; ok = e >= 0; ec = np.where(ok, e, 0)
        ok &= (s['subj'][ec] == s['subj'][o]) & (s['pos'][ec] >= kl - 1) & (s['pos'][ec] + HMAX <= s['seglen'][ec] - 1)
        dtod = np.abs(s['tod'][ec] - s['tod'][o]); dtod = np.minimum(dtod, 1 - dtod)
        ok &= dtod < 10 / 1440
        nb[:, k - 1] = np.where(ok, e, -1)
    qk = key_features(s, o, cfg['key'])
    d = np.zeros(nb.shape, np.float32)
    for k in range(nd):
        m = nb[:, k] >= 0
        if m.any(): d[m, k] = ((key_features(s, nb[m, k], cfg['key']) - qk[m]) ** 2).sum(1)
    return nb.astype(np.int32), d


def mem_bounds(cfg):
    """Start indices of the 2nd, 3rd ... analogue sets (for set-indicator features)."""
    b, k = [], cfg['K']
    if cfg.get('key2'): b.append(k); k += cfg.get('K2', cfg['K'])
    if cfg.get('daily'): b.append(k)
    return b


class PEM(nn.Module):
    def __init__(self, ctx_len, K, hid=256, use_mem=True, drop=0.1, an_key=0, n_ind=0):
        super().__init__()
        self.use_mem = use_mem
        self.ctx = nn.Sequential(nn.Linear(ctx_len + 3, 2 * hid), nn.GELU(), nn.Dropout(drop), nn.Linear(2 * hid, hid), nn.GELU())
        hd = hid
        if use_mem:
            self.phi = nn.Sequential(nn.Linear(HMAX + 5 + max(an_key - 1, 0) + int(n_ind), 128), nn.GELU(), nn.Linear(128, 128), nn.GELU())
            self.att_q = nn.Linear(hid, 128); self.att_v = nn.Linear(128, 1)
            hd = hid + 128 + HMAX
        self.head = nn.Sequential(nn.Linear(hd, hid), nn.GELU(), nn.Dropout(drop), nn.Linear(hid, HMAX))

    def forward(self, xc, an=None, am=None):
        h = self.ctx(xc)
        if not self.use_mem:
            return self.head(h)
        p = self.phi(an)                                   # [B,K,128]
        sc = self.att_v(torch.tanh(p + self.att_q(h)[:, None, :])).squeeze(-1)
        sc = sc.masked_fill(~am, -1e4)
        w = torch.softmax(sc, 1) * am                      # all-missing rows -> zeros
        w = w / w.sum(1, keepdim=True).clamp_min(1e-6)
        pool = (w[..., None] * p).sum(1)
        fut = (w[..., None] * an[..., :HMAX]).sum(1)
        return self.head(torch.cat([h, pool, fut], 1)) + fut


class Batcher:
    """Builds model inputs from global arrays by index gather."""
    def __init__(self, s, ctx_len, an_key=0, bounds=()):
        self.bounds = list(bounds) if not isinstance(bounds, int) else ([bounds] if bounds > 0 else [])  # set-indicator starts
        self.g = torch.from_numpy(s['g']); self.tod = torch.from_numpy(s['tod']); self.L = ctx_len
        self.ak = an_key; self.ko = torch.arange(-an_key + 1, 0) if an_key > 1 else torch.zeros(0, dtype=torch.long)  # analogue's recent past vs query's (residual)
        self.off = torch.arange(-ctx_len + 1, 1); self.fo = torch.arange(1, HMAX + 1)

    def __call__(self, o, nbr=None, dist=None):
        o = torch.from_numpy(o).long()
        last = self.g[o]
        W = self.g[o[:, None] + self.off[None]]
        ang = 2 * np.pi * self.tod[o]
        xc = torch.cat([(W - last[:, None]) / SC, ((last - 140) / SC)[:, None], torch.cos(ang)[:, None], torch.sin(ang)[:, None]], 1)
        an = am = None
        if nbr is not None:
            nb = torch.from_numpy(nbr).long(); am = nb >= 0; nbc = nb.clamp_min(0)
            gl = self.g[nbc]
            fut = (self.g[nbc[..., None] + self.fo] - gl[..., None]) / SC
            d = torch.from_numpy(dist.astype(np.float32)); d = torch.where(am, d, torch.zeros_like(d))
            dt = 2 * np.pi * (self.tod[nbc] - self.tod[o][:, None])
            age = torch.log1p((o[:, None] - nbc).clamp_min(0).float() / 288.0)
            an = torch.cat([fut, torch.sqrt(d)[..., None], torch.cos(dt)[..., None], torch.sin(dt)[..., None], age[..., None],
                            ((gl - last[:, None]) / SC)[..., None]]
                           + ([((self.g[nbc[..., None] + self.ko] - gl[..., None])
                                - (self.g[o[:, None, None] + self.ko] - last[:, None, None])) / SC] if self.ak > 1 else [])
                           + [(torch.arange(nb.shape[1]) >= b).float()[None, :, None].expand(nb.shape[0], -1, 1) for b in self.bounds],
                           -1) * am[..., None]
        return xc, an, am

    def target(self, o):
        o = torch.from_numpy(o).long()
        last = self.g[o]
        yi = (o[:, None] + self.fo).clamp_max(len(self.g) - 1)
        return (self.g[yi] - last[:, None]) / SC


def restrict_history(s, o, nbr, max_days):
    if max_days is None or nbr is None: return nbr
    nbr = nbr.copy(); bad = (o[:, None] - nbr) > max_days * 288; nbr[bad & (nbr >= 0)] = -1
    return nbr


def predict(model, B, o, nbr, dist, bs=4096):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(o), bs):
            sl = slice(i, i + bs)
            xc, an, am = B(o[sl], None if nbr is None else nbr[sl], None if dist is None else dist[sl])
            out.append(model(xc, an, am).numpy() * SC + B.g[torch.from_numpy(o[sl]).long()].numpy()[:, None])
    return np.concatenate(out)


def evaluate(s, o, P, hs=HORIZONS):
    """participant-mean RMSE per horizon (benchmark aggregation); P [n,18] absolute predictions."""
    res = {}
    subj = s['subj'][o]
    for h in hs:
        ok = s['pos'][o] + h <= s['seglen'][o] - 1
        e = P[ok, h - 1] - s['g'][o[ok] + h]
        sb = subj[ok]
        r = np.sqrt(np.bincount(sb, e ** 2) / np.maximum(np.bincount(sb), 1))
        res[h] = float(r[np.bincount(sb) > 0].mean())
    return res


def run(cfg):
    cfg = {**DEFAULT, **cfg}
    torch.manual_seed(cfg['seed']); np.random.seed(cfg['seed'])
    s = load_series(); B = Batcher(s, cfg['ctx_len'], cfg['an_key'], mem_bounds(cfg))
    use_mem = cfg['mem'] != 'none'
    subj_ds = s['subjects'].dataset.values
    o_fit = origins(s, 0, stride=cfg['stride'])
    if cfg['exclude_datasets']:
        o_fit = o_fit[~np.isin(subj_ds[s['subj'][o_fit]], cfg['exclude_datasets'])]
    o_val = origins(s, 1, min_future=3)
    if cfg['exclude_datasets']:  # leave-one-dataset-out: held-out participants are not used for model selection either
        o_val = o_val[~np.isin(subj_ds[s['subj'][o_val]], cfg['exclude_datasets'])]
    nb_fit = d_fit = nb_val = d_val = None
    if use_mem:
        nb_fit, d_fit = mem_for(s, o_fit, cfg, 'fit'); nb_val, d_val = mem_for(s, o_val, cfg, 'val')
        nb_fit = restrict_history(s, o_fit, nb_fit, cfg['max_hist_days']); nb_val = restrict_history(s, o_val, nb_val, cfg['max_hist_days'])
    model = PEM(cfg['ctx_len'], cfg['K'], cfg['hid'], use_mem, cfg['drop'], cfg['an_key'], len(mem_bounds(cfg)))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['wd'])
    steps = cfg['epochs'] * int(np.ceil(len(o_fit) / cfg['bs']))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg['lr'], total_steps=steps, pct_start=0.1)
    cnt = np.bincount(s['subj'][o_fit], minlength=s['subj'].max() + 1).astype(np.float64)
    wt = cnt[s['subj'][o_fit]] ** (-cfg['bal']); wt = torch.from_numpy((wt / wt.mean()).astype(np.float32))  # participant balancing
    best, best_state, hist = 1e9, None, []
    for ep in range(cfg['epochs']):
        model.train(); t = time.time(); perm = np.random.permutation(len(o_fit)); tl = 0
        for i in range(0, len(perm), cfg['bs']):
            bi = perm[i:i + cfg['bs']]; o = o_fit[bi]
            xc, an, am = B(o, None if nb_fit is None else nb_fit[bi], None if d_fit is None else d_fit[bi])
            loss = (((model(xc, an, am) - B.target(o)) ** 2).mean(1) * wt[bi]).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tl += loss.item() * len(bi)
        Pv = predict(model, B, o_val, nb_val, d_val); ev = evaluate(s, o_val, Pv)
        hist.append(dict(ep=ep, train_loss=tl / len(perm), **{f'val_rmse_{h*5}': v for h, v in ev.items()}, sec=time.time() - t))
        print(json.dumps(hist[-1]), flush=True)
        if ev[6] < best:
            best = ev[6]; best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    out = ROOT / 'outputs' / cfg['out']; out.mkdir(parents=True, exist_ok=True)
    res = dict(cfg=cfg, hist=hist, best_val_30=best, val=evaluate(s, o_val, predict(model, B, o_val, nb_val, d_val)))
    torch.save(best_state, out / f"{cfg['name']}.pt")
    if cfg['test']:
        o_te = origins(s, 2, min_future=3)
        nb_te = d_te = None
        if use_mem:
            nb_te, d_te = mem_for(s, o_te, cfg, 'test'); nb_te = restrict_history(s, o_te, nb_te, cfg['max_hist_days'])
        Pt = predict(model, B, o_te, nb_te, d_te)
        np.savez_compressed(out / f"{cfg['name']}_testpred.npz", o=o_te, P=Pt[:, [h - 1 for h in HORIZONS]].astype(np.float32))
        res['test'] = evaluate(s, o_te, Pt)
    json.dump(res, open(out / f"{cfg['name']}.json", 'w'), indent=1, default=str)
    print('BEST val', res['val'], flush=True)
    return res


if __name__ == '__main__':
    for a in (sys.argv[1:] or ['{}']):  # each argument: JSON string or path to a .json config (run sequentially)
        cfgs = json.load(open(a)) if a.endswith('.json') else json.loads(a)
        for c in (cfgs if isinstance(cfgs, list) else [cfgs]):
            run(c)
