"""Build compact arrays for the whole study.

Output data/proc/series.npz with one global time-ordered array per participant (train portion then test portion):
  g      float32 glucose (mg/dL)
  tod    float32 time of day in [0,1)
  subj   int32 participant index
  part   int8   0 = fit (first 90 % of train portion), 1 = val (last 10 %), 2 = test (benchmark last 20 %)
  seg    int32  global contiguous-segment id (segments never cross partitions; step > 6 min breaks)
  pos    int32  position inside its segment
  seglen int32  length of its segment
plus subjects.csv (index, key, dataset, subject_id, n_train, n_test).
"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, __file__.rsplit('\\', 1)[0].rsplit('/', 1)[0])
from cgm_lib import ROOT, load_split, segments

OUT = ROOT / 'data' / 'proc'; OUT.mkdir(parents=True, exist_ok=True)
VAL_FRAC = 0.10


def main():
    tr, te = load_split('train'), load_split('test')
    keys = sorted(tr.index)
    G, T, S, P, SEG, POS, SL = [], [], [], [], [], [], []
    rows, sid = [], 0
    for si, k in enumerate(keys):
        a, b = tr.loc[k], te.loc[k]
        ts_tr = np.asarray(a.timestamp, float); o = np.argsort(ts_tr); ts_tr = ts_tr[o]; bg_tr = np.asarray(a.BGvalue, float)[o]
        ncut = int(np.floor(len(ts_tr) * (1 - VAL_FRAC)))
        parts = [(ts_tr[:ncut], bg_tr[:ncut], 0), (ts_tr[ncut:], bg_tr[ncut:], 1),
                 (np.asarray(b.timestamp, float), np.asarray(b.BGvalue, float), 2)]
        for ts, bg, p in parts:
            for t_s, g_s in segments(ts, bg):
                n = len(g_s)
                G.append(g_s.astype(np.float32)); T.append(((t_s % 86400) / 86400).astype(np.float32))
                S.append(np.full(n, si, np.int32)); P.append(np.full(n, p, np.int8))
                SEG.append(np.full(n, sid, np.int32)); POS.append(np.arange(n, dtype=np.int32)); SL.append(np.full(n, n, np.int32))
                sid += 1
        rows.append(dict(idx=si, key=k, dataset=a.dataset, subject_id=a.subject_id, n_train=len(ts_tr), n_test=len(b.timestamp)))
    cat = np.concatenate
    np.savez_compressed(OUT / 'series.npz', g=cat(G), tod=cat(T), subj=cat(S), part=cat(P), seg=cat(SEG), pos=cat(POS), seglen=cat(SL))
    pd.DataFrame(rows).to_csv(OUT / 'subjects.csv', index=False)
    print('points', sum(map(len, G)), 'segments', sid, 'subjects', len(keys))


if __name__ == '__main__':
    main()
