"""Benchmark LSTM (Martinsson et al. 2019 as configured in GlucoFM-Bench full-shot), re-implemented in PyTorch.

Input 144 x 1 (glucose * 0.01) -> LSTM(256) -> Dense 512 ReLU, Dropout .2 -> Dense 256 ReLU, Dropout .3 -> (mu, exp std);
Gaussian NLL, Adam 1e-3, batch 1024, training windows with stride 12, one model per horizon, early stopping on the
validation partition (patience as configured; the original used 50 with 10,000 max epochs).
usage: py notebooks/cgm_lstm.py <horizon_steps> [max_epochs] [patience] [seed] [test 0/1]
"""
import sys, json, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cgm_lib import ROOT, CTX
from cgm_mem import load_series, origins

import os; torch.set_num_threads(int(os.environ.get("CGM_THREADS", 8)))


class Martinsson(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 256, batch_first=True)
        with torch.no_grad():  # unit_forget_bias=True
            self.lstm.bias_ih_l0[256:512].fill_(1.0); self.lstm.bias_hh_l0[256:512].zero_()
        self.mlp = nn.Sequential(nn.Linear(256, 512), nn.ReLU(), nn.Dropout(0.2), nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3))
        self.mu = nn.Linear(256, 1); self.ls = nn.Linear(256, 1)

    def forward(self, x):
        _, (h, _) = self.lstm(x[..., None]); z = self.mlp(h[-1])
        return self.mu(z).squeeze(-1), torch.exp(self.ls(z)).squeeze(-1)


def main():
    H = int(sys.argv[1]); maxep = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    pat = int(sys.argv[3]) if len(sys.argv) > 3 else 8; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 42
    do_test = len(sys.argv) > 5 and sys.argv[5] == '1'
    torch.manual_seed(seed); np.random.seed(seed)
    dev = os.environ.get('CGM_DEVICE', 'cpu'); tag = os.environ.get('CGM_TAG', '')
    s = load_series(); g = torch.from_numpy(s['g']).to(dev)
    off = torch.arange(-CTX + 1, 1, device=dev)
    o_fit = origins(s, 0, need_future=H, stride=12); o_val = origins(s, 1, need_future=H)
    X = lambda o: g[torch.from_numpy(o).long().to(dev)[:, None] + off] * 0.01
    Y = lambda o: g[torch.from_numpy(o).long().to(dev) + H] * 0.01
    m = Martinsson().to(dev); opt = torch.optim.Adam(m.parameters(), 1e-3)
    def val_rmse(o):
        m.eval(); P = []
        with torch.no_grad():
            for i in range(0, len(o), 8192): P.append(m(X(o[i:i + 8192]))[0].cpu().numpy() / 0.01)
        P = np.concatenate(P); e = P - s['g'][o + H]; sb = s['subj'][o]
        r = np.sqrt(np.bincount(sb, e ** 2) / np.maximum(np.bincount(sb), 1)); return float(r[np.bincount(sb) > 0].mean()), P
    best, bstate, wait, hist = 1e9, None, 0, []
    for ep in range(maxep):
        m.train(); t = time.time()
        for i in range(0, len(o_fit), 1024):  # shuffle False in the original
            o = o_fit[i:i + 1024]; mu, sd = m(X(o)); y = Y(o)
            loss = (torch.log(sd) + 0.5 * ((y - mu) / sd) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        v, _ = val_rmse(o_val); hist.append((ep, v, time.time() - t)); print(H, ep, round(v, 3), round(time.time() - t), flush=True)
        if v < best: best, bstate, wait = v, {k: x.clone() for k, x in m.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= pat: break
    m.load_state_dict(bstate)
    out = ROOT / 'outputs' / 'baselines'; out.mkdir(parents=True, exist_ok=True)
    res = dict(H=H, seed=seed, best_val=best, hist=hist)
    torch.save(bstate, out / f'lstm_h{H}_s{seed}.pt')
    if do_test:
        o_te = origins(s, 2, need_future=H); v, P = val_rmse(o_te); res['test'] = v
        np.savez_compressed(out / f'lstm_h{H}_s{seed}_testpred.npz', o=o_te, P=P.astype(np.float32))
        try:  # external cohort (no training on it)
            su = load_series('ucht'); gu = torch.from_numpy(su['g']).to(dev); ou = origins(su, 2, need_future=H)
            with torch.no_grad():
                m.eval(); Pu = m(gu[torch.from_numpy(ou).long().to(dev)[:, None] + off] * 0.01)[0].cpu().numpy() / 0.01
            np.savez_compressed(out / f'lstm_h{H}_s{seed}_ucht.npz', o=ou, P=Pu.astype(np.float32))
        except FileNotFoundError:
            pass
    json.dump(res, open(out / f'lstm_h{H}_s{seed}.json', 'w'))
    print('DONE', res.get('best_val'), res.get('test'))


if __name__ == '__main__':
    main()
