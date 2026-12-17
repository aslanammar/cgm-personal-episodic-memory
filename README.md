# Personal Episodic Memory (PEM) for CGM glucose forecasting

Code, protocol, experiment log and result tables for the study
**"Remembering one's own glucose: gradient-free personalisation of continuous glucose forecasting with a personal
episodic memory"**.

PEM forecasts CGM glucose 15–90 min ahead. For each forecast it retrieves, strictly causally, the person's own past
episodes most similar to the present (2-h and 6-h trajectory keys) and the episodes at the same clock time on the
previous 7 days, and fuses their known futures with a small context encoder through attention. Personalisation
happens through memory lookup only — no per-person training — at about 3 ms per forecast on one CPU core.

## Main results (GlucoFM-Bench open-access cohorts, 497,581 test windows, participant-mean RMSE, mg/dL)

| Method | 15 min | 30 min | 60 min | 90 min |
|---|---|---|---|---|
| Persistence | 10.43 | 18.07 | 28.37 | 35.13 |
| LSTM replica (GlucoFM-Bench configuration, 30-epoch cap; trained to convergence: 15.19 at 30 min) | 7.95 | 15.26 | 26.09 | 32.57 |
| Chronos-2, 12-h context (zero-shot) | 8.12 | 15.62 | 26.30 | 32.85 |
| LightGBM | 7.45 | 14.51 | 24.07 | 29.50 |
| Same network without memory (seed mean) | 7.55 | 14.50 | 23.88 | 29.29 |
| No-memory + per-participant fine-tuning | 7.38 | 13.97 | 22.71 | 27.65 |
| **PEM (seed mean, primary)** | **7.15** | **13.54** | **21.81** | **26.38** |
| PEM (3-seed ensemble) | 7.12 | 13.49 | 21.70 | 26.22 |

Best published GlucoFM-Bench result, pooled over the same ten cohorts (participant-weighted): 14.35 mg/dL at 30 min.
On a fixed subset (9,915 windows) PEM with memory capped at 28 days (as for the foundation models): 13.33 / 21.67 mg/dL
at 30 / 60 min vs TimesFM-2.5 13.62 / 22.70 and Chronos-2 13.65 / 22.41 with up to 28 days of history. Memory frozen at
the end of training: 13.65 mg/dL (fine-tuning 13.97). Leave-one-dataset-out (each cohort excluded from training, its
participants contribute memory only): PEM 13.70 / 22.13 mg/dL vs 14.88 / 24.57 for the no-memory network under the
same exclusion. Weaknesses: hypoglycaemia (PEM worse than persistence and Chronos-2) and short histories. Full tables:
`outputs/tables/` (revision analyses: `rev_*.csv`, `notebooks/cgm_revision.py`).

## Repository layout

| Path | Content |
|---|---|
| `protocol.md` | analysis protocol written before training, with dated amendments |
| `experiment_log.md` | every development and final experiment, including rejected ideas |
| `notebooks/cgm_lib.py`, `cgm_prep.py`, `cgm_prep_ucht.py` | data loading, benchmark windowing, preprocessing |
| `notebooks/cgm_mem.py` | causal personal-memory retrieval (exact k-NN) |
| `notebooks/cgm_train.py` | PEM / no-memory model, training and evaluation |
| `notebooks/cgm_baselines.py`, `cgm_lstm.py`, `cgm_tsfm.py`, `cgm_finetune.py` | comparators |
| `notebooks/cgm_gpu.py`, `build_notebooks.py` | Kaggle GPU notebook (LSTM, Chronos-2, TimesFM-2.5) |
| `notebooks/cgm_analysis.py`, `cgm_analysis_ext.py`, `cgm_xai.py`, `cgm_latency.py` | statistics, external/LODO, ablations, explainability, latency |
| `outputs/configs/` | frozen configurations (final, ablation, leave-one-dataset-out) |
| `outputs/tables/` | all result tables used in the paper |
| `outputs/kaggle/` | comparator results transferred from the Kaggle log (with checksums) |
| `outputs/final/*.json, *.pt` | training histories and weights of the final models |
| `paper/make_paper_figures.py` | figures |

## Reproduce

```bash
pip install torch numpy pandas scipy scikit-learn lightgbm pyarrow openpyxl
# data: GlucoFM-Bench open release (Hugging Face glucofmbench/GlucoFM-Bench) -> data/raw/glucofm/{train,test}.parquet
python notebooks/cgm_prep.py                    # arrays + 90/10 fit/val split of the training portion
python notebooks/dl_ucht.py && python notebooks/cgm_prep_ucht.py   # external cohort (evaluation only)
python notebooks/cgm_train.py outputs/configs/final.json            # PEM and no-memory, 3 seeds (CPU)
python notebooks/cgm_baselines.py test                               # classical comparators
python notebooks/cgm_train.py outputs/configs/lodo_a.json && python notebooks/cgm_train.py outputs/configs/lodo_b.json  # LODO
python notebooks/cgm_analysis.py && python notebooks/cgm_analysis_ext.py all && python notebooks/lodo_summary.py
python notebooks/make_ablation_seeds.py && python notebooks/cgm_train.py outputs/configs/ablation_seeds.json   # 3-seed ablations
python notebooks/cgm_lstm.py 6 200 15 123 1                         # LSTM replica to convergence (30 min)
python notebooks/cgm_revision.py all                                 # revision analyses (rev_*.csv)
```

The raw data are not redistributed here; see the original licences (GlucoFM-Bench: CC BY-NC-SA 4.0 aggregate;
UCHTT1DM: CC BY-NC-ND 4.0, used for evaluation only).

## Licence
MIT (code). Data remain under their original licences.
