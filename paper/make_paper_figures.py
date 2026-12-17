"""Publication figures for the PEM CGM-forecasting study. Palette: validated categorical order reused from studies 1-3
(blue, orange, green, amber, pink, violet; CVD-checked), recessive grid, thin marks, direct labels where few series.
usage: py paper/make_paper_figures.py [fig ids ...]   -> paper/figures/*.png (600 dpi) and *.pdf"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]; TAB = ROOT / 'outputs' / 'tables'; FIG = ROOT / 'paper' / 'figures'
FIG.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT / 'notebooks'))
C1, C2, C3, C4, C5, C7 = '#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#6250d6'
INK, INK2, MUTED, GRID, AXIS = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.5,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.titlesize': 9, 'axes.titleweight': 'bold',
                     'legend.frameon': False, 'savefig.dpi': 600})
NAMES = {'persistence': 'Persistence', 'ridge': 'Ridge AR', 'lgbm': 'LightGBM', 'lstm_s42': 'LSTM (our replica)',
         'chronos2_144': 'Chronos-2 12 h', 'chronos2_144_sub': 'Chronos-2 12 h', 'timesfm_144_sub': 'TimesFM-2.5 12 h',
         'chronos2_full': 'Chronos-2 full history', 'timesfm_full': 'TimesFM-2.5 full history', 'knn': 'Analogue mean',
         'none_ens': 'No-memory network', 'none_s42_ft4': 'Fine-tuned per person', 'lgbm_mem': 'LightGBM + memory',
         'pem_ens': 'PEM (ours, seed ensemble)'}


def save(fig, name):
    fig.savefig(FIG / f'{name}.png', bbox_inches='tight'); fig.savefig(FIG / f'{name}.pdf', bbox_inches='tight'); plt.close(fig)
    print('saved', name)


def box(ax, x, y, w, h, text, fc, fs=7):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.01,rounding_size=0.015', fc=fc, ec=AXIS, lw=0.7))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=INK)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=INK2, lw=0.8))


def fig1_architecture():
    fig, ax = plt.subplots(figsize=(7.2, 3.4)); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off'); ax.grid(False)
    # timeline sketch
    t = np.linspace(0, 1, 400); g = 0.5 + 0.18 * np.sin(2 * np.pi * t * 4) + 0.06 * np.sin(2 * np.pi * t * 17)
    ax.plot(0.02 + 0.56 * t, 0.80 + 0.12 * (g - 0.5), color=C1, lw=1)
    ax.axvline(0.58, ymin=0.70, ymax=0.97, color=INK2, lw=0.6, ls='--'); ax.text(0.585, 0.93, 'origin t', fontsize=6.5, color=INK2)
    ax.add_patch(Rectangle((0.43, 0.73), 0.15, 0.14, fc='none', ec=C1, lw=0.8)); ax.text(0.505, 0.885, '12-h context', ha='center', fontsize=6, color=C1)
    for x0 in (0.06, 0.20, 0.33):
        ax.add_patch(Rectangle((x0, 0.73), 0.05, 0.14, fc='none', ec=C2, lw=0.8))
    ax.text(0.20, 0.885, 'retrieved past episodes (key + known future)', ha='center', fontsize=6, color=C2)
    ax.text(0.01, 0.97, 'Participant history (memory = all episodes whose 90-min future ended before t)', fontsize=7, color=INK, weight='bold')
    box(ax, 0.01, 0.36, 0.19, 0.22, 'Key: last 2 h shape,\nlevel, slope,\ntime of day\n→ K=32 nearest', '#fde1d4', 6)
    box(ax, 0.22, 0.36, 0.17, 0.22, 'Key: last 6 h\n→ K=16 nearest', '#fde1d4', 6)
    box(ax, 0.41, 0.36, 0.17, 0.22, 'Same clock time\non each of the\nprevious 7 days', '#fde1d4', 6)
    box(ax, 0.01, 0.04, 0.57, 0.22, 'Analogue encoder φ (per retrieved episode):\n18-step future increments, distance, Δtime of day, age,\nlevel difference, 2-h key residual, set indicator\n→ context-conditioned attention pooling', '#f0efec', 6)
    box(ax, 0.62, 0.36, 0.18, 0.22, 'Context encoder\nMLP (144 values,\nlevel, time of day)', '#cde2fb', 6)
    box(ax, 0.83, 0.22, 0.16, 0.30, 'Head: pooled\nanalogues + weighted\nanalogue future +\ncontext → 18-step\nforecast (15–90 min)', '#d7f0e5', 6)
    for x in (0.105, 0.305, 0.495): arrow(ax, x, 0.72, x, 0.59); arrow(ax, x, 0.36, x, 0.27)
    arrow(ax, 0.55, 0.72, 0.70, 0.59); arrow(ax, 0.58, 0.15, 0.83, 0.30); arrow(ax, 0.80, 0.47, 0.83, 0.42)
    ax.text(0.91, 0.06, 'no per-person training:\npersonalisation =\nmemory lookup', fontsize=5.8, color=INK2, ha='center')
    save(fig, 'fig1_architecture')


def fig2_main():
    S = pd.read_csv(TAB / 'main_all_windows.csv'); Ss = pd.read_csv(TAB / 'main_subset.csv')
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=False)
    panels = [(axs[0], S, ['persistence', 'chronos2_144', 'lstm_s42', 'lgbm', 'none_ens', 'none_s42_ft4', 'pem_ens'], 'a  All test windows (497,581)'),
              (axs[1], Ss, ['lstm_s42', 'timesfm_144_sub', 'chronos2_full', 'timesfm_full', 'pem_ens'], 'b  Fixed subset (9,915 windows)')]
    cols = {'persistence': MUTED, 'chronos2_144': C4, 'lstm_s42': C2, 'lgbm': C5, 'none_ens': C7, 'none_s42_ft4': INK2,
            'pem_ens': C1, 'timesfm_144_sub': C4, 'chronos2_full': C3, 'timesfm_full': C5}
    G = pd.read_csv(ROOT / 'outputs' / 'kaggle' / 'gpu_summary.csv'); G = G[G.set == 'subset']
    for ax, T, ms, title in panels:
        for m in ms:
            d = T[T.method == m].sort_values('h')
            if T is Ss and m in ('lstm_s42', 'timesfm_144_sub'):  # all four horizons from the Kaggle summary
                g = G[G.method == m].sort_values('h'); d = pd.DataFrame({'h': g.h, 'rmse': g.rmse, 'lo': g.rmse, 'hi': g.rmse})
                ci = d.set_index('h')
                for _, r in T[T.method == m].iterrows(): ci.loc[r.h, ['lo', 'hi']] = [r.lo, r.hi]
                d = ci.reset_index()
            if not len(d): continue
            lw = 2.0 if m == 'pem_ens' else 1.0
            ax.plot(d.h, d.rmse, marker='o', ms=3, lw=lw, color=cols.get(m, INK2), label=NAMES.get(m, m), zorder=3 if m == 'pem_ens' else 2)
            ax.fill_between(d.h, d.lo, d.hi, color=cols.get(m, INK2), alpha=0.12, lw=0)
        if T is Ss and (TAB / 'rev_mem28_subset.csv').exists():
            M = pd.read_csv(TAB / 'rev_mem28_subset.csv'); d = M[M.method == 'pem_seedmean_mem28'].sort_values('h')
            ax.plot(d.h, d.rmse, marker='s', ms=3, lw=1.2, ls='--', color=C1, label='PEM, memory ≤ 28 d (seed mean)', zorder=3)
        ax.set_xticks([15, 30, 60, 90]); ax.set_xlabel('Forecast horizon (min)'); ax.set_ylabel('RMSE (mg/dL), participant mean')
        ax.set_title(title, loc='left'); ax.legend(fontsize=6, loc='upper left')
    save(fig, 'fig2_main_results')


def fig3_per_dataset():
    P = pd.read_csv(TAB / 'per_dataset_30min.csv', index_col=0)
    ms = [m for m in ['persistence', 'lstm_s42', 'chronos2_144', 'none_ens', 'pem_ens'] if m in P.columns]
    P = P.drop(index='Overall', errors='ignore').sort_values('pem_ens')
    cols = {'persistence': MUTED, 'lstm_s42': C2, 'chronos2_144': C4, 'none_ens': C7, 'pem_ens': C1}
    fig, ax = plt.subplots(figsize=(7.2, 3.0)); y = np.arange(len(P))
    for i, m in enumerate(ms):
        ax.scatter(P[m], y, s=18 if m == 'pem_ens' else 12, color=cols[m], label=NAMES.get(m, m), zorder=3, edgecolor='white', linewidth=0.5)
    for i, (k, r) in enumerate(P.iterrows()):
        ax.plot([r[ms].min(), r[ms].max()], [i, i], color=GRID, lw=1, zorder=1)
    pub = pd.read_csv(TAB / 'published_glucofmbench_30min.csv', comment='#').set_index('dataset')
    best = pub.drop(columns=['persistence_pub']).min(axis=1).reindex(P.index)
    ax.scatter(best, y, marker='D', s=14, facecolor='none', edgecolor=INK, linewidth=0.8, label='Best published [11]', zorder=4)
    ax.set_yticks(y); ax.set_yticklabels([k.replace('_', ' ') for k in P.index]); ax.set_xlabel('30-min RMSE (mg/dL), participant mean')
    ax.legend(fontsize=6, ncol=6, loc='lower center', bbox_to_anchor=(0.5, 1.0)); save(fig, 'fig3_per_dataset')


def fig4_paired():
    from cgm_analysis import read_kaggle_pp
    from cgm_mem import load_series
    s = load_series(); ds = s['subjects'].dataset.values
    T = pd.read_csv(TAB / 'subjects_all_windows.csv'); Ts = pd.read_csv(TAB / 'subjects_subset.csv')
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.5))
    for ax, (TT, ref, oth, lab) in zip(axs, [(T, 'pem_ens', 'lstm_s42', 'LSTM (benchmark)'), (T, 'pem_ens', 'chronos2_144', 'Chronos-2 12 h'),
                                            (Ts, 'pem_ens', 'timesfm_full', 'TimesFM-2.5 full history')]):
        a = TT[(TT.method == ref) & (TT.h == 30)].set_index('subj').rmse; b = TT[(TT.method == oth) & (TT.h == 30)].set_index('subj').rmse
        j = a.index.intersection(b.index); lim = [0, float(np.nanpercentile(np.r_[a[j], b[j]], 99.5)) * 1.05]
        ax.scatter(b[j], a[j], s=5, color=C1, alpha=0.6, lw=0); ax.plot(lim, lim, color=INK2, lw=0.7, ls='--')
        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel(f'{lab} RMSE'); ax.set_ylabel('PEM RMSE')
        ax.set_title(f'{np.mean(a[j] < b[j]) * 100:.0f}% of participants better', loc='left', fontsize=7.5)
    save(fig, 'fig4_paired_participants')


def fig5_history_lodo():
    H = pd.read_csv(TAB / 'history_length.csv'); L = pd.read_csv(TAB / 'lodo_by_dataset.csv')
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={'wspace': 0.55})
    x = [str(v) for v in H.max_days]
    for c, h in zip([C1, C2, C3, C4], [15, 30, 60, 90]):
        axs[0].plot(range(len(H)), H[f'rmse_{h}'], marker='o', ms=3, lw=1.2, color=c, label=f'{h} min')
        nm = pd.read_csv(TAB / 'main_all_windows.csv'); nm = nm[(nm.method == 'none_s42') & (nm.h == h)].rmse
        if len(nm): axs[0].axhline(nm.values[0], color=c, lw=0.8, ls='--', alpha=0.8)
    axs[0].set_xticks(range(len(H))); axs[0].set_xticklabels(x); axs[0].set_xlabel('Memory restricted to the last … days')
    axs[0].plot([], [], color=INK2, lw=0.8, ls='--', label='no memory')
    axs[0].set_ylabel('Test RMSE (mg/dL)'); axs[0].set_title('a  History available at inference', loc='left'); axs[0].legend(fontsize=6, ncol=2)
    d = L[L.h == 30].set_index('held')
    if {'lodo_pem', 'lodo_none'} <= set(d.columns):
        d = d.sort_values('lodo_pem'); y = np.arange(len(d))
        axs[1].hlines(y, d['lodo_pem'], d['lodo_none'], color='#B8B8B8', lw=1.2, zorder=1)
        axs[1].scatter(d['lodo_none'], y, s=18, color=C7, label='No-memory, cohort unseen', zorder=3)
        axs[1].scatter(d['lodo_pem'], y, s=18, color=C1, label='PEM, cohort unseen', zorder=3)
        if 'pem_ens_indist' in d: axs[1].scatter(d['pem_ens_indist'], y, marker='|', s=60, lw=1.2, color=INK, label='PEM, cohort in training', zorder=4)
        axs[1].set_yticks(y); axs[1].set_yticklabels([k.replace('_', ' ') for k in d.index], fontsize=6.5)
        axs[1].set_xlabel('30-min RMSE (mg/dL)'); axs[1].set_title('b  Leave-one-dataset-out (cohort unseen)', loc='left')
        axs[1].legend(fontsize=5.8, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, handletextpad=0.3, columnspacing=0.8)
    save(fig, 'fig5_history_lodo')


def fig6_clinical():
    C = pd.read_csv(TAB / 'clinical_strata.csv'); K = pd.read_csv(ROOT / 'outputs' / 'kaggle' / 'gpu_summary.csv')
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ms = [('pem_ens', C1), ('none_ens', C7), ('lgbm', C5), ('persistence', MUTED)]
    strata = ['rmse_hypo', 'rmse_in', 'rmse_hyper']; xl = ['<70', '70–180', '>180']
    w = 0.135; xs = np.arange(3)
    rows = [(m, c, C[(C.method == m) & (C.h == 30)]) for m, c in ms]
    rows.insert(2, ('lstm_s42', C2, K[(K.method == 'lstm_s42') & (K.set == 'all') & (K.h == 30)]))
    rows.insert(3, ('chronos2_144', C4, K[(K.method == 'chronos2_144') & (K.set == 'all') & (K.h == 30)]))
    for i, (m, c, r) in enumerate(rows):
        if not len(r): continue
        axs[0].bar(xs + (i - 2.5) * w, [r[k].values[0] for k in strata], width=w * 0.9, color=c, label=NAMES.get(m, m))
    axs[0].set_xticks(xs); axs[0].set_xticklabels(xl); axs[0].set_xlabel('Reference glucose range (mg/dL)'); axs[0].set_ylabel('30-min RMSE (mg/dL)')
    axs[0].set_title('a  Error by glycaemic range', loc='left'); axs[0].legend(fontsize=5.8)
    # Clarke zone A by horizon
    for m, c in [('pem_ens', C1), ('none_ens', C7), ('persistence', MUTED)]:
        d = C[C.method == m].sort_values('h'); axs[1].plot(d.h, d.clarkeA, marker='o', ms=3, color=c, label=NAMES.get(m, m))
    d = K[(K.method == 'lstm_s42') & (K.set == 'all')].sort_values('h'); axs[1].plot(d.h, d.clarkeA, marker='o', ms=3, color=C2, label='LSTM (our replica)')
    d = K[(K.method == 'chronos2_144') & (K.set == 'all')].sort_values('h'); axs[1].plot(d.h, d.clarkeA, marker='o', ms=3, color=C4, label='Chronos-2 12 h')
    axs[1].set_xticks([15, 30, 60, 90]); axs[1].set_xlabel('Horizon (min)'); axs[1].set_ylabel('Clarke zone A (%)'); axs[1].set_title('b  Clinical accuracy', loc='left'); axs[1].legend(fontsize=5.8)
    save(fig, 'fig6_clinical')


def fig7_training():
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    for name, c, lab in [('pem_s42', C1, 'PEM'), ('none_s42', C7, 'No-memory')]:
        for sd, ls in ((42, '-'), (123, '--'), (2026, ':')):
            f = ROOT / 'outputs' / 'final' / f"{name.split('_')[0]}_s{sd}.json"
            if not f.exists(): continue
            h = pd.DataFrame(json.load(open(f))['hist'])
            ax.plot(h.ep + 1, h.val_rmse_30, ls=ls, color=c, lw=1, label=f'{lab} seed {sd}')
    ax.set_xlabel('Epoch'); ax.set_ylabel('Validation 30-min RMSE'); ax.legend(fontsize=5.5); save(fig, 'fig7_training_curves')


def fig8_xai():
    z = np.load(ROOT / 'outputs' / 'xai' / 'attention.npz', allow_pickle=True)
    fig = plt.figure(figsize=(7.2, 2.9)); gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 1, 1])
    ax = fig.add_subplot(gs[0])
    # example whose forecast is closest to the attention-weighted analogue future (memory-driven forecast)
    wf = np.array([np.nansum(z['ex_w'][i][:, None] * np.nan_to_num(z['ex_fut'][i]), 0) + z['ex_ctx'][i][-1] for i in range(len(z['ex_o']))])
    k = int(np.argmin(np.abs(wf - z['ex_pred']).mean(1) / (1 + np.abs(z['ex_true'][:, -1] - z['ex_ctx'][:, -1]) / 50)))
    dname = str(z['ds'][np.searchsorted(z['o'], z['ex_o'][k])])
    ctx = z['ex_ctx'][k][-48:]; tt = np.arange(-47, 1) * 5; tf = np.arange(1, 19) * 5
    w = z['ex_w'][k]; fut = z['ex_fut'][k]; top = np.argsort(-np.nan_to_num(w))[:6]
    for j in top:
        ax.plot(tf, ctx[-1] + fut[j], color=C2, lw=0.6 + 4 * w[j], alpha=0.7)
    ax.plot(tt, ctx, color=INK, lw=1.2, label='context'); ax.plot(tf, z['ex_true'][k], color=INK2, lw=1.2, ls='--', label='observed')
    ax.plot(tf, z['ex_pred'][k], color=C1, lw=2, label='PEM forecast'); ax.plot([], [], color=C2, lw=1.5, label='top analogue futures\n(width ∝ attention)')
    ax.axvline(0, color=AXIS, lw=0.6); ax.set_xlabel('Minutes from origin'); ax.set_ylabel('Glucose (mg/dL)'); ax.legend(fontsize=5.5, loc='upper left')
    ax.set_title(f'a  Worked example ({dname})', loc='left')
    ax2 = fig.add_subplot(gs[1]); M = z['mass']; ds = z['ds']; names = ['2-h key', '6-h key', 'daily']
    u = sorted(set(ds.tolist())); bottom = np.zeros(len(u))
    for j, c in enumerate([C1, C3, C4]):
        v = np.array([M[ds == d, j].mean() for d in u]); ax2.barh(range(len(u)), v, left=bottom, color=c, label=names[j], height=0.7); bottom += v
    ax2.set_yticks(range(len(u))); ax2.set_yticklabels([d.replace('_', ' ').replace(' Open', '') for d in u], fontsize=6); ax2.set_xlabel('Attention mass'); ax2.grid(False)
    ax2.legend(fontsize=5.5, ncol=3, loc='lower center', bbox_to_anchor=(0.5, 1.0), handlelength=1)
    ax2.set_title('b  Attention by set', loc='left', pad=14)
    ax3 = fig.add_subplot(gs[2]); wa = z['wage'][np.isfinite(z['wage']) & (z['wage'] > 0)]
    ax3.hist(wa, bins=np.logspace(-1, np.log10(max(wa.max(), 2)), 40), color=C1, edgecolor='white', linewidth=0.3); ax3.set_xscale('log'); ax3.set_xticks([0.1, 1, 10, 100]); ax3.set_xticklabels(['0.1', '1', '10', '100'])
    ax3.set_xlabel('Attention-weighted analogue age (days)'); ax3.set_ylabel('Test windows'); ax3.set_title('c  How far back', loc='left')
    fig.tight_layout(); save(fig, 'fig8_xai_attention')


FIGS = {'1': fig1_architecture, '2': fig2_main, '3': fig3_per_dataset, '4': fig4_paired, '5': fig5_history_lodo,
        '6': fig6_clinical, '7': fig7_training, '8': fig8_xai}
if __name__ == '__main__':
    for k in (sys.argv[1:] or FIGS):
        try: FIGS[k]()
        except FileNotFoundError as e: print('skip', k, e)
