"""Shared data handling for the CGM forecasting study (GlucoFM-Bench open-access protocol).

Protocol (reproduced from GlucoFM-Bench, Lu et al. 2026, and its public code):
  * one row per participant in train/test parquet; test = last 20 % of each participant's record (chronological)
  * 5-min grid; a time step > 6 min is a segment boundary (gaps < 1 h were already linearly interpolated upstream)
  * windows are formed inside each partition and inside each segment: context C=144 steps (12 h),
    target = value h steps after the last context value, h in {3, 6, 12, 18} (15/30/60/90 min)
  * evaluation stride 1; RMSE/MAE per participant, then the unweighted mean (SD) over participants
"""
from __future__ import annotations
import numpy as np, pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw' / 'glucofm'
HORIZONS = (3, 6, 12, 18)
CTX = 144
STEP = 300.0


def load_split(split: str) -> pd.DataFrame:
    d = pd.read_parquet(RAW / f'{split}.parquet')
    d['key'] = d['dataset'] + '::' + d['subject_id'].astype(str)
    return d.set_index('key')


def segments(ts: np.ndarray, bg: np.ndarray, max_dt: float = 360.0):
    """Split one partition into contiguous 5-min segments. Returns list of (ts_seg, bg_seg)."""
    ts = np.asarray(ts, float); bg = np.asarray(bg, float)
    o = np.argsort(ts, kind='stable'); ts, bg = ts[o], bg[o]
    br = np.where(np.diff(ts) > max_dt)[0] + 1
    return [(a, b) for a, b in zip(np.split(ts, br), np.split(bg, br))]


def window_index(seg_len: int, ctx: int, h: int, stride: int = 1):
    """Start indices i of windows x = s[i:i+ctx], y = s[i+ctx+h-1] (GlucoFM-Bench sequence_to_supervised)."""
    total = seg_len - ctx - h + 1
    return np.arange(0, max(total, 0), stride)


def subject_metrics(df: pd.DataFrame, pred_col='pred', true_col='y', by=('key',)):
    """df rows = forecasts. Returns per-participant RMSE/MAE."""
    e = df[pred_col].values - df[true_col].values
    g = pd.DataFrame({'key': df['key'].values, 'se': e ** 2, 'ae': np.abs(e)})
    s = g.groupby('key').agg(mse=('se', 'mean'), mae=('ae', 'mean'), n=('se', 'size'))
    s['rmse'] = np.sqrt(s['mse'])
    s['dataset'] = [k.split('::')[0] for k in s.index]
    return s


def summarise(subj: pd.DataFrame, metric='rmse'):
    """Per-dataset and overall mean (SD) over participants (unweighted)."""
    t = subj.groupby('dataset')[metric].agg(['mean', 'std', 'size'])
    t.loc['Overall'] = [subj[metric].mean(), subj[metric].std(), len(subj)]
    return t
