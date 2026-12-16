"""Apply a trained PEM / no-memory model to any series file and partition (no gradient updates).

usage: py notebooks/cgm_eval.py <out_dir> <run_name> <series_tag ('' | ucht)> <part> [subset] [max_hist_days]
Writes outputs/<out_dir>/<run_name>__<tag|main>_p<part>[_subset][_hNd].npz (origins o, P [n,18]).
"""
import sys, json
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cgm_lib import ROOT
from cgm_mem import load_series, origins, eval_subset, knn_personal
from cgm_train import PEM, Batcher, predict, evaluate, restrict_history, mem_bounds, mem_for


def apply(out_dir, name, tag='', part=2, subset=False, max_days=None, s=None):
    """max_days: memory limited to the most recent max_days days (nearest neighbours re-searched inside that window;
    daily analogues older than the window removed)."""
    cfg = json.load(open(ROOT / 'outputs' / out_dir / f'{name}.json'))['cfg']
    if max_days is not None:
        cfg = {**cfg, 'key': {**cfg['key'], 'max_age_days': max_days}}
        if cfg.get('key2'): cfg['key2'] = {**cfg['key2'], 'max_age_days': max_days}
    s = s or load_series(tag)
    use_mem = cfg['mem'] != 'none'
    m = PEM(cfg['ctx_len'], cfg['K'], cfg['hid'], use_mem, cfg['drop'], cfg.get('an_key', 0), len(mem_bounds(cfg)))
    m.load_state_dict(torch.load(ROOT / 'outputs' / out_dir / f'{name}.pt')); B = Batcher(s, cfg['ctx_len'], cfg.get('an_key', 0), mem_bounds(cfg))
    o = eval_subset(s, part=part) if subset else origins(s, part, min_future=3)
    nb = d = None
    if use_mem:
        nb, d = mem_for(s, o, cfg, f"eval{tag}_p{part}{'s' if subset else ''}")
        nb = restrict_history(s, o, nb, max_days if max_days is not None else cfg.get('max_hist_days'))
    P = predict(m, B, o, nb, d)
    return o, P, evaluate(s, o, P)


if __name__ == '__main__':
    out_dir, name, tag, part = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    subset = len(sys.argv) > 5 and sys.argv[5] == 'subset'
    md = float(sys.argv[6]) if len(sys.argv) > 6 else None
    o, P, ev = apply(out_dir, name, tag, part, subset, md)
    f = ROOT / 'outputs' / out_dir / f"{name}__{tag or 'main'}_p{part}{'_subset' if subset else ''}{f'_h{md:g}d' if md else ''}.npz"
    np.savez_compressed(f, o=o, P=P.astype(np.float32))
    print(json.dumps(ev))
