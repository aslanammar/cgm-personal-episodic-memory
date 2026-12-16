"""Gradient personalisation comparator: per-participant fine-tuning of a trained model.

usage: py notebooks/cgm_finetune.py <out_dir> <run_name> <mode: select|test> [epochs list e.g. 1,3,6] [lr]
select: fine-tune on each participant's fit windows, evaluate on that participant's val windows after each epoch count.
test:   fine-tune on fit+val windows with the selected epoch count (first value of the list), predict the test partition.
Works for no-memory and memory models (memory retrieval unchanged).
"""
import sys, os, json, copy, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
torch.set_num_threads(int(os.environ.get('CGM_THREADS', 4)))
from cgm_lib import ROOT, HORIZONS
from cgm_mem import load_series, origins
from cgm_train import PEM, Batcher, predict, evaluate, mem_for, mem_bounds


def main():
    out_dir, name, mode = sys.argv[1], sys.argv[2], sys.argv[3]
    eps = [int(x) for x in (sys.argv[4] if len(sys.argv) > 4 else '1,2,4,8').split(',')]
    lr = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-4
    cfg = json.load(open(ROOT / 'outputs' / out_dir / f'{name}.json'))['cfg']
    s = load_series(); use_mem = cfg['mem'] != 'none'
    B = Batcher(s, cfg['ctx_len'], cfg.get('an_key', 0), mem_bounds(cfg))
    base = PEM(cfg['ctx_len'], cfg['K'], cfg['hid'], use_mem, cfg['drop'], cfg.get('an_key', 0), len(mem_bounds(cfg)))
    base.load_state_dict(torch.load(ROOT / 'outputs' / out_dir / f'{name}.pt'))
    if mode == 'select':
        o_tr = origins(s, 0, stride=1); o_ev = origins(s, 1, min_future=3)
    else:
        o_tr = np.concatenate([origins(s, 0, stride=1), origins(s, 1, stride=1)]); o_ev = origins(s, 2, min_future=3)
    nb_tr = d_tr = nb_ev = d_ev = None
    if use_mem:
        nb_tr, d_tr = mem_for(s, o_tr, {**cfg, 'K': cfg['K']}, f'ft{mode}tr'); nb_ev, d_ev = mem_for(s, o_ev, cfg, f'ft{mode}ev')
    sub_tr, sub_ev = s['subj'][o_tr], s['subj'][o_ev]
    P = {e: np.zeros((len(o_ev), 18), np.float32) for e in eps}
    t = time.time(); rng = np.random.default_rng(0)
    for k, si in enumerate(np.unique(sub_ev)):
        itr = np.where(sub_tr == si)[0]; iev = np.where(sub_ev == si)[0]
        m = copy.deepcopy(base); opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
        done = 0
        for e in sorted(eps):
            while done < e:
                m.train(); perm = rng.permutation(itr)
                for i in range(0, len(perm), 256):
                    bi = perm[i:i + 256]
                    xc, an, am = B(o_tr[bi], None if nb_tr is None else nb_tr[bi], None if d_tr is None else d_tr[bi])
                    loss = ((m(xc, an, am) - B.target(o_tr[bi])) ** 2).mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                done += 1
            P[e][iev] = predict(m, B, o_ev[iev], None if nb_ev is None else nb_ev[iev], None if d_ev is None else d_ev[iev])
        if k % 50 == 0: print(k, f'{time.time()-t:.0f}s', flush=True)
    res = {e: evaluate(s, o_ev, P[e]) for e in eps}
    od = ROOT / 'outputs' / out_dir
    if mode == 'test':
        e = eps[0]; np.savez_compressed(od / f'{name}_ft{e}_testpred.npz', o=o_ev, P=P[e][:, [h - 1 for h in HORIZONS]])
    json.dump({str(k): v for k, v in res.items()}, open(od / f'{name}_ft_{mode}.json', 'w'), indent=1)
    print(json.dumps({str(k): v for k, v in res.items()}))


if __name__ == '__main__':
    main()
