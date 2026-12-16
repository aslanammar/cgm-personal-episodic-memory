"""External cohort UCHTT1DM (11 healthy, 9 T1D; Guardian 3, 5 min). Benchmark preprocessing:
5-min grid, linear interpolation of gaps < 1 h, longer gaps = segment boundaries, per-participant chronological 80/20.
Output data/proc/series_ucht.npz in the same format as series.npz (part 0 = history/training portion, 2 = test)."""
import numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw' / 'ucht'; OUT = ROOT / 'data' / 'proc'


def regularise(ts, v):
    """ts datetime64, v values (NaN allowed) -> list of contiguous 5-min segments with gaps < 1 h interpolated."""
    s = pd.Series(v, index=pd.DatetimeIndex(ts)).dropna()
    s = s[~s.index.duplicated()].sort_index()
    s.index = s.index.round('5min'); s = s[~s.index.duplicated()]
    full = s.reindex(pd.date_range(s.index[0], s.index[-1], freq='5min'))
    isn = full.isna().values
    # run lengths of missing values
    segs, start = [], 0
    i, n = 0, len(full)
    vals = full.values.copy()
    while i < n:
        if isn[i]:
            j = i
            while j < n and isn[j]: j += 1
            if (j - i) >= 12:  # >= 1 h missing -> boundary
                segs.append((start, i)); start = j
            i = j
        else:
            i += 1
    segs.append((start, n))
    out = []
    for a, b in segs:
        x = pd.Series(vals[a:b], index=full.index[a:b]).interpolate(limit_area='inside')
        if len(x) and not x.isna().any(): out.append(x)
    return out


def main():
    G, T, S, P, SEG, POS, SL, rows = [], [], [], [], [], [], [], []
    sid = 0
    for si, f in enumerate(sorted(RAW.glob('*_Glucose.xlsx'))):
        d = pd.read_excel(f); d.columns = ['ts', 'v_interp', 'v']
        segs = regularise(d.ts.values, d.v.values.astype(float))
        n = sum(len(x) for x in segs); cut = int(np.floor(n * 0.8)); k = 0
        for x in segs:
            for part, lo, hi in ((0, 0, max(0, min(len(x), cut - k))), (2, max(0, min(len(x), cut - k)), len(x))):
                y = x.iloc[lo:hi]
                if len(y) == 0: continue
                tod = ((y.index.hour * 60 + y.index.minute) / 1440.0).values.astype(np.float32)
                G.append(y.values.astype(np.float32)); T.append(tod); S.append(np.full(len(y), si, np.int32))
                P.append(np.full(len(y), part, np.int8)); SEG.append(np.full(len(y), sid, np.int32))
                POS.append(np.arange(len(y), dtype=np.int32)); SL.append(np.full(len(y), len(y), np.int32)); sid += 1
            k += len(x)
        name = f.name.replace('_Glucose.xlsx', '')
        rows.append(dict(idx=si, key='UCHTT1DM::' + name, dataset='UCHTT1DM', subject_id=name, n_train=cut, n_test=n - cut,
                         group='T1D' if name.startswith('T1DM') else 'ND'))
    cat = np.concatenate
    np.savez_compressed(OUT / 'series_ucht.npz', g=cat(G), tod=cat(T), subj=cat(S), part=cat(P), seg=cat(SEG), pos=cat(POS), seglen=cat(SL))
    pd.DataFrame(rows).to_csv(OUT / 'subjects_ucht.csv', index=False)
    print(pd.DataFrame(rows).describe(), sid)


if __name__ == '__main__':
    main()
