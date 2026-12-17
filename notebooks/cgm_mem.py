"""Window indexing and causal personal-memory retrieval."""
from __future__ import annotations
import numpy as np, pandas as pd, torch
from cgm_lib import ROOT, CTX

PROC = ROOT / 'data' / 'proc'
HMAX = 18


def load_series(tag=''):
    """tag '' = GlucoFM-Bench open data; 'ucht' = external UCHTT1DM cohort."""
    sfx = f'_{tag}' if tag else ''
    z = np.load(PROC / f'series{sfx}.npz')
    s = {k: z[k] for k in z.files}
    s['subjects'] = pd.read_csv(PROC / f'subjects{sfx}.csv')
    return s


def origins(s, part, need_future=HMAX, stride=1, min_future=None):
    """Global indices o (last context value) inside partition `part` with a full 12-h context.
    need_future: steps that must exist after o inside the segment (training: 18; evaluation: 3)."""
    nf = need_future if min_future is None else min_future
    m = (s['part'] == part) & (s['pos'] >= CTX - 1) & (s['pos'] + nf <= s['seglen'] - 1)
    o = np.where(m)[0]
    if stride > 1:  # stride inside each segment, anchored at the first valid origin
        k = s['pos'][o] - (CTX - 1)
        o = o[k % stride == 0]
    return o


def eval_subset(s, part=2, n_per=32, seed=2026):
    """Fixed random subset of origins (<= n_per per participant) whose full 18-step future exists.
    Used for computationally expensive comparators; every method is also reported on this subset."""
    o = origins(s, part, need_future=HMAX)
    rng = np.random.default_rng(seed); keep = []
    sb = s['subj'][o]
    for si in np.unique(sb):
        ix = o[sb == si]
        keep.append(np.sort(rng.choice(ix, min(n_per, len(ix)), replace=False)))
    return np.concatenate(keep)


def episode_index(s, keylen):
    """Memory episodes: indices e with keylen-1 past points and HMAX future points in the same segment."""
    m = (s['pos'] >= keylen - 1) & (s['pos'] + HMAX <= s['seglen'] - 1)
    return np.where(m)[0]


def key_features(s, idx, cfg):
    """Retrieval key for index i: last `keylen` values relative to g[i] (shape), level, time of day, recent slope."""
    g, L = s['g'], cfg['keylen']
    off = np.arange(-L + 1, 1)
    W = g[idx[:, None] + off[None, :]]
    last = W[:, -1:]
    shape = (W[:, :-1] - last) / 30.0 * cfg['w_shape'] / np.sqrt(L - 1)
    level = (last - 140.0) / 50.0 * cfg['w_level']
    ang = 2 * np.pi * s['tod'][idx]
    tod = np.stack([np.cos(ang), np.sin(ang)], 1) * cfg['w_tod']
    slope = ((W[:, -1] - W[:, -4]) / 15.0)[:, None] * cfg['w_slope']
    return np.concatenate([shape, level, tod, slope], 1).astype(np.float32)


@torch.no_grad()
def knn_personal(s, queries, cfg, K=32, block=1024, pool='personal', exclude_subject_of=None):
    """For each query origin o return K nearest memory episodes e of the same participant with e + HMAX <= o.
    pool='population': memory = episodes of all *other* participants in the fit partition (ablation).
    Returns (nbr int32 [n,K], -1 if missing; dist float32 [n,K])."""
    ep_all = episode_index(s, cfg['keylen'])
    subj = s['subj']
    n = len(queries)
    nbr = np.full((n, K), -1, np.int32); dist = np.full((n, K), np.inf, np.float32)
    qsub = subj[queries]
    if pool == 'personal':
        esub = subj[ep_all]
        for si in np.unique(qsub):
            qi = np.where(qsub == si)[0]; q = queries[qi]
            e = ep_all[esub == si]
            if cfg.get('freeze_before_test'):  # revision: memory frozen at the end of the training portion
                e = e[s['part'][e + HMAX] != 2]
            if len(e) == 0: continue
            Mk = torch.from_numpy(key_features(s, e, cfg)); m2 = (Mk ** 2).sum(1)
            Qk = torch.from_numpy(key_features(s, q, cfg))
            lim = np.searchsorted(e + HMAX, q, side='right')  # number of causal episodes per query
            ma = cfg.get('max_age_days')  # optional: memory limited to the most recent ma days (history ablation)
            lo = np.searchsorted(e, q - int(ma * 288), side='left') if ma else np.zeros(len(q), np.int64)
            for b0 in range(0, len(q), block):
                sl = slice(b0, b0 + block)
                Lmax = int(lim[sl].max())
                if Lmax == 0: continue
                Qb = Qk[sl]
                D = (Qb ** 2).sum(1, keepdim=True) + m2[None, :Lmax] - 2 * Qb @ Mk[:Lmax].T
                col = torch.arange(Lmax)[None, :]
                D[col >= torch.from_numpy(lim[sl])[:, None]] = float('inf')
                if ma: D[col < torch.from_numpy(lo[sl])[:, None]] = float('inf')
                k = min(K, Lmax)
                v, ix = torch.topk(D, k, dim=1, largest=False)
                ixn = ix.numpy(); vn = v.numpy()
                good = np.isfinite(vn)
                nb = np.where(good, e[ixn], -1)
                nbr[qi[sl], :k] = nb; dist[qi[sl], :k] = np.where(good, np.maximum(vn, 0), np.inf)
    else:  # population memory: fit-partition episodes of other participants (subsampled for cost)
        e = ep_all[(s['part'][ep_all] == 0)]
        rng = np.random.default_rng(0)
        if len(e) > cfg.get('pop_max', 200000):
            e = np.sort(rng.choice(e, cfg.get('pop_max', 200000), replace=False))
        Mk = torch.from_numpy(key_features(s, e, cfg)); m2 = (Mk ** 2).sum(1); esub = torch.from_numpy(subj[e])
        Qk = torch.from_numpy(key_features(s, queries, cfg))
        for b0 in range(0, n, block):
            sl = slice(b0, b0 + block)
            Qb = Qk[sl]
            D = (Qb ** 2).sum(1, keepdim=True) + m2[None] - 2 * Qb @ Mk.T
            D[esub[None, :] == torch.from_numpy(qsub[sl])[:, None]] = float('inf')
            v, ix = torch.topk(D, K, dim=1, largest=False)
            nbr[sl] = e[ix.numpy()]; dist[sl] = np.maximum(v.numpy(), 0)
    return nbr, dist
