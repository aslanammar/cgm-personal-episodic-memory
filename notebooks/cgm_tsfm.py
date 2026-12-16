"""Zero-shot time-series foundation models (Chronos-2, TimesFM-2.5) on the same test windows.

usage: py notebooks/cgm_tsfm.py <chronos2|timesfm> <ctx: 144|full> <set: subset|all> [threads] [part]
  ctx=full -> the participant's whole history before the origin (train portion + earlier test data), truncated to
  MAXCTX most recent points; segments are concatenated (gaps > 1 h collapsed), as an LLM/TSFM 'full history' input.
Writes outputs/tsfm/<model>_<ctx>_<set>.npz with origins o and predictions P [n,18].
"""
import sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cgm_lib import ROOT, CTX
from cgm_mem import load_series, origins, eval_subset

MAXCTX = 8064


def main():
    name, ctx, which = sys.argv[1], sys.argv[2], sys.argv[3]
    torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 8)
    part = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    tag = sys.argv[6] if len(sys.argv) > 6 else ''
    dev = __import__('os').environ.get('CGM_DEVICE', 'cpu')
    s = load_series(tag); g = s['g']; subj = s['subj']
    o = eval_subset(s, part=part) if which == 'subset' else origins(s, part, min_future=3)
    if __import__('os').environ.get('CGM_SMOKE'): o = o[:300]
    first = np.zeros(subj.max() + 1, np.int64); first[subj[::-1]] = np.arange(len(subj))[::-1]  # first index per subject
    if ctx == 'full':
        st = np.maximum(first[subj[o]], o - MAXCTX + 1)
    else:
        st = o - CTX + 1
    order = np.argsort(o - st)  # similar lengths together
    bs = int(__import__('os').environ.get('CGM_BS_FULL' if ctx == 'full' else 'CGM_BS', 64 if ctx == 'full' else 256))
    if name == 'chronos2':
        from chronos import Chronos2Pipeline
        pipe = Chronos2Pipeline.from_pretrained('amazon/chronos-2', device_map=dev)
        def fc(xs):
            _, mean = pipe.predict_quantiles([torch.tensor(x)[None] for x in xs], prediction_length=18, quantile_levels=[0.5])
            return np.stack([m[0].float().cpu().numpy() for m in mean])
    else:
        import timesfm
        mdl = timesfm.TimesFM_2p5_200M_torch.from_pretrained('google/timesfm-2.5-200m-pytorch')
        mdl.compile(timesfm.ForecastConfig(max_context=MAXCTX if ctx == 'full' else 160, max_horizon=128, normalize_inputs=True,
                                           per_core_batch_size=bs,
                                           use_continuous_quantile_head=True, force_flip_invariance=True,
                                           infer_is_positive=True, fix_quantile_crossing=True))
        def fc(xs):
            pt, _ = mdl.forecast(horizon=18, inputs=xs); return np.asarray(pt)[:, :18]
    P = np.zeros((len(o), 18), np.float32); t = time.time()
    for i in range(0, len(o), bs):
        ix = order[i:i + bs]
        P[ix] = fc([g[a:b + 1].astype(np.float32) for a, b in zip(st[ix], o[ix])])
        if (i // bs) % 20 == 0: print(f'{i}/{len(o)} {time.time()-t:.0f}s', flush=True)
    out = ROOT / 'outputs' / 'tsfm'; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f'{name}_{ctx}_{which}_p{part}{tag}.npz', o=o, P=P)
    print('DONE', time.time() - t)


if __name__ == '__main__':
    main()
