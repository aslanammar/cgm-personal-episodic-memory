"""Summary statistics of the leave-one-dataset-out run for the manuscript text (reads outputs/tables/lodo_*.csv)."""
from pathlib import Path
import pandas as pd

TAB = Path(__file__).resolve().parents[1] / 'outputs' / 'tables'
T = pd.read_csv(TAB / 'lodo_subjects.csv')
L = pd.read_csv(TAB / 'lodo_by_dataset.csv')
pub = pd.read_csv(TAB / 'published_glucofmbench_30min.csv', comment='#').set_index('dataset')
own = pd.read_csv(TAB / 'per_dataset_30min.csv').set_index('dataset')
for h in (15, 30, 60, 90):
    g = lambda m: T[(T.method == m) & (T.h == h)].set_index('subj').rmse
    a, b, c = g('lodo_pem'), g('lodo_none'), g('none_ens_indist')
    j = a.index.intersection(b.index).intersection(c.index)
    print(f'h={h}: n={len(j)} frac LODO-PEM < LODO-none {(a[j] < b[j]).mean():.3f}; < in-dist none {(a[j] < c[j]).mean():.3f}')
L30 = L[L.h == 30].set_index('held')
x = L30[['lodo_pem', 'lodo_none', 'pem_ens_indist', 'none_ens_indist']].join(pub[['lstm_full_pub']]).join(own[['lstm_s42', 'none_s42_ft4']])
print(x.to_string())
print('cohorts LODO-PEM < LODO-none (all h):', {h: int((L[L.h == h].lodo_pem < L[L.h == h].lodo_none).sum()) for h in (15, 30, 60, 90)})
print('30 min: LODO-PEM < in-dist none', int((x.lodo_pem < x.none_ens_indist).sum()), '; < own LSTM', int((x.lodo_pem < x.lstm_s42).sum()),
      '; < published LSTM', int((x.lodo_pem < x.lstm_full_pub).sum()), '; < fine-tuned', int((x.lodo_pem < x.none_s42_ft4).sum()))
