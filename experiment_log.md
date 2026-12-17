# Experiment log — CGM forecasting with a personal episodic memory

All numbers are participant-mean RMSE (mg/dL) unless stated. "val" = last 10 % of each participant's training portion.
Test numbers of PEM appear only after the FROZEN entry. (Correction 2026-12-17: test results of the comparators — which
do not depend on PEM — were logged before FROZEN; see protocol amendment A5.)

## 2026-12-16 — setup
- Topic chosen after literature scan (GlucoFM-Bench 2606.06881, GlucoAgent 2611.04126, GlyRAG 2601.05353, CGM-LSM
  2412.09727, NeurIPS-2026 TSFM personalisation study). Rationale: new disease (diabetes), new problem type (forecasting),
  CPU-feasible, public multi-cohort benchmark with published numbers.
- Data: GlucoFM-Bench HF release, 11 open datasets, 529 participants, 2.87 M points; train/test parquet rows are the
  same participants (test = last 20 %, starts after train ends) → per-participant chronological split confirmed.
- Persistence reproduction on test (our windowing, 30 min): AZT1D 23.10 (paper 23.36), BIG 16.92 (16.91),
  Bris 22.27 (22.24), CGMacros 17.98 (19.44), D1NAMO 28.25 (28.18), HUPA 22.36 (22.27), Hall 13.93 (13.65),
  ShT1 16.97 (17.18), ShT2 15.28 (15.03), UOM 25.23 (24.95). Close except CGMacros → published numbers are secondary
  context only; all primary comparisons are re-run in our pipeline (protocol §6).
- protocol.md v1.0 written before training.

## 2026-12-16 — memory feasibility (no training)
- Analogue mean forecast (K nearest causal episodes of the same participant, key = 2-h shape + level + time of day),
  val 15/30/60 min: K=32 → 7.37 / 13.68 / 22.70 vs persistence 9.48 / 16.74 / 27.13. Without time of day: 7.47 / 14.20 /
  24.07. keylen 36: 7.36 / 13.83 / 23.02. kNN for 175k queries takes ~22 s on CPU.
- Smoke test (1 epoch, stride 8): PEM 7.31 / 13.50 / 22.11 / 27.12; same network without memory 7.69 / 14.43 / 23.89 / 29.50.

## 2026-12-16 — d01 (stride 2, 8 epochs, OneCycle lr 1e-3, MLP context encoder 147→512→256, K=32, key 2 h + tod 0.5)
- Note: two CPU jobs with 8 OpenMP threads each on 8 physical cores slowed both >5×; now PEM 5 threads, LSTM 3.
- val 15/30/60/90: PEM 6.65 / **12.60** / 20.99 / 26.23 (best epoch 6); no-memory 6.89 / 13.31 / 22.51 / 28.08.
  Memory gain −0.71 (30 min, −5.3 %), −1.52 (60 min), −1.85 (90 min).
- Per-dataset val 30/60 min (PEM vs none): AZT1D 18.96/29.21 vs 19.70/30.79; BIG 12.30/14.04 vs 13.06/16.12;
  Bris 14.37/23.66 vs 14.61/24.25; CGMacros 9.82/13.25 vs 10.72/14.75; HUPA 15.75/29.72 vs 16.34/30.66;
  Hall 10.32/13.77 vs 11.70/16.96; ShT1 10.36/22.00 vs 10.60/21.60; ShT2 9.75/18.10 vs 10.47/20.14;
  UOM 21.03/33.81 vs 21.57/35.21 → gain on 9/9 datasets at 30 min, 8/9 at 60 min.
- Benchmark LSTM replica (h=6, 3 threads, ~450-530 s/epoch): val 20.44, 17.46, 16.52, 15.60, 15.23, 15.54 (epochs 0-5);
  stopped locally (too slow on CPU) and moved to Kaggle GPU (see below).

## 2026-12-16 — d02 sweep (one change at a time vs d01_mem)
- K=64: val 6.69 / 12.62 / 20.86 / 25.91 (30 min unchanged, 60/90 min −0.1/−0.3).
- w_tod 1.0: 6.68 / 12.66 / 21.00 / 26.18 (worse than 0.5).
- dropout 0.2 + weight decay 1e-3: 6.64 / **12.57** / 20.90 / 26.07 (small gain → adopted).
- key length 4 h (48): 6.71 / 12.66 / 20.92 / 26.12 (worse at 15/30 min).
- Classical comparators on val (fitted on fit windows, stride 30 min): ridge AR 7.62 / 14.70 / 24.98 / 31.19;
  LightGBM (context + time-of-day features) 6.83 / 13.31 / 22.74 / 28.40; analogue mean (kNN only) 7.37 / 13.68 /
  22.70 / 28.16; **LightGBM + memory summary features 6.57 / 12.64 / 21.41 / 26.68** → the memory gain is
  model-agnostic (LightGBM −5.0 % at 30 min, −5.9 % at 60 min).
- Averaging PEM (d02_drop2) and LightGBM+memory 50/50: 6.54 / 12.48 / 20.92 / 26.09 (small gain).
- Kaggle v1 run stopped after ~17 min: TimesFM ran with the default per_core_batch_size=1 (no progress) and each LSTM
  horizon needs ~15 min on a T4 (h=3, seed 42: val 7.42 after 37 epochs). v2 = LSTM seed 42 × 4 horizons, TSFMs on
  the fixed subset (+ UCHTT1DM), Chronos-2 12-h on all windows last; 70-min guard (≈1.6 GPU-h left this week).

## 2026-12-16 — d03 sweep (vs d01_mem, drop 0.1)
- Participant-balanced loss (weight ∝ n^-0.5): 6.70 / 12.66 / 21.01 / 26.27 → worse, rejected (bal 1.0 not run).
- Analogue key residual (analogue's last 2 h minus query's, 23 extra features per analogue): 6.55 / **12.51** / 21.05 /
  26.30 → better at 15/30 min, slightly worse at 60/90.
- Two key scales (2 h, K=32 + 6 h, K2=16, indicator feature): 6.64 / 12.58 / **20.86 / 25.90** → better at 60/90 min.
- Gradient personalisation comparator (per-participant fine-tuning of d01_none on its fit windows, lr 1e-4, batch 256):
  1 / 2 / 4 / 8 / 16 epochs → 30-min val 12.95 / 12.87 / **12.78** / 12.94 / 13.36 (60 min 21.68 / 21.53 / 21.45 /
  21.95 / 23.00). Selected: 4 epochs. PEM without any per-person training is better (12.51–12.60).
- Kaggle v2 (partial log): LSTM replica val h=6 14.23 (epoch 26), h=12 24.85 (test 26.09), h=3 ≈7.42.
- d04: combine drop 0.2 + wd 1e-3 + analogue key residual + two key scales; stride 2 (8 epochs) and stride 1 (6 epochs).
  d04_a (stride 2): val 6.53 / **12.43** / 20.87 / 26.12 (best so far at 30 min).

## 2026-12-16 — Kaggle v2 comparator results (fixed a priori, test partition; read from the log, checksums verified)
- All test windows (participant-mean RMSE 15/30/60/90): LSTM replica (seed 42) 7.95 / 15.27 / 26.09 / 32.57;
  Chronos-2 zero-shot 12-h 8.12 / 15.62 / 26.30 / 32.86. (Our persistence: 10.43 / 18.07 / 28.37 / 35.13.)
- Fixed subset (≤ 32 origins/participant, 9,915 windows, 313 participants): TimesFM-2.5 12-h 7.36 / 14.67 / 25.37 /
  32.38; Chronos-2 12-h 7.82 / 15.29 / 26.02 / 32.86; **TimesFM-2.5 full history (≤ 28 d) 6.95 / 13.62 / 22.70 / 28.11;
  Chronos-2 full history 7.11 / 13.65 / 22.41 / 27.60**; LSTM 7.71 / 14.91 / 25.91 / 32.67. → long-context TSFMs are
  the strongest comparator (consistent with GlucoAgent's full-history finding).
- UCHTT1DM (external, 18 participants with windows): LSTM 9.46 / 16.09 / 27.82 / 35.09; Chronos-2 12-h 9.03 / 14.66 /
  21.09 / 23.79; Chronos-2 full 8.47 / 13.75 / 19.71 / 23.13; TimesFM 12-h 8.94 / 14.40 / 20.62 / 23.12; TimesFM full
  8.56 / 13.92 / 19.95 / 23.62.
- LSTM replica val (test) per horizon: 7.42 (7.95) after 30 epochs, 14.23 (15.27) after 30 epochs (still improving
  slowly at the 30-epoch cap), 24.85 (26.09), 31.54 (32.57). Note the cap vs the original patience-50 setting.
- Rough dev check on 300 validation windows (first participants of the val subset, CPU; TimesFM full context costs
  ~2.5 s/window on CPU so a full val comparison was not feasible): TimesFM-full vs PEM d04_a 30/60 min 19.51 vs 18.85,
  28.42 vs 26.76.
- New component under test: "daily analogues" = the participant's episodes at the same clock time on each of the
  previous 7 days (behavioural periodicity), appended as a third analogue set with set-indicator features.
- d04_b (stride 1, 6 epochs): 6.53 / 12.50 / 20.98 / 26.13 → overfits earlier, no gain over stride 2; stride 2 kept.
- **d05_daily (d04_a + 7 daily analogues): 6.50 / 12.30 / 20.43 / 25.36** (−1.1 % / −2.1 % / −2.9 % at 30/60/90 min
  vs d04_a).
- d05_h512 (hidden 512): 12.47 at epoch 3 vs 12.39 for hidden 256 at the same epoch → stopped, hidden 256 kept.
- d06: 14 daily analogues 6.50 / 12.30 / 20.42 / 25.36 = same as 7 → 7 kept (simpler); 28 not completed (stopped).

## 2026-12-16 ~16:40 — FROZEN
Final PEM configuration (chosen on validation only): MLP context encoder (147→512→256, GELU, dropout 0.2), personal
memory with three analogue sets — K=32 nearest episodes by 2-h key (shape/30, level/50, time of day ×0.5, 15-min slope),
K2=16 by 6-h key, and the same clock time on each of the previous 7 days — each analogue described by its 18-step
future, key distance, time-of-day difference, age, level difference, 2-h key residual vs the query (23 values) and set
indicators; distance-aware attention pooling; output = attention-weighted analogue future + learned correction.
AdamW (wd 1e-3), OneCycle lr 1e-3, batch 512, 8 epochs, training windows stride 2 (10 min), checkpoint = best
participant-mean 30-min val RMSE. No-memory comparator = same network without the memory branch.
Final runs: 3 seeds (42, 123, 2026) of PEM and no-memory; ablations (seed 42): no daily set, no 6-h set, no key
residual, no time of day, population memory instead of personal memory (other participants' fit episodes, 50k pool,
no daily set); leave-one-dataset-out for PEM and no-memory (10 held-out datasets); per-participant fine-tuning of the
no-memory model (4 epochs, lr 1e-4); classical comparators refitted on fit+val; external UCHTT1DM with memory = each
participant's own earlier data.

## 2026-12-16 — first test results after FROZEN
- PEM seed 42 (val 12.31): test all windows 7.14 / 13.53 / 21.82 / 26.36; fixed subset 6.91 / 13.35 / 21.70 / 26.62
  (TimesFM-2.5 full history 6.95 / 13.62 / 22.70 / 28.11; Chronos-2 full history 7.11 / 13.65 / 22.41 / 27.60).
- Classical (refitted on fit+val): persistence 10.43 / 18.07 / 28.37 / 35.13; ridge 8.21 / 15.79 / 25.93 / 31.76;
  LightGBM 7.45 / 14.51 / 24.07 / 29.50; analogue mean 8.27 / 15.08 / 23.94 / 29.00; LightGBM + memory 7.25 / 13.86 /
  22.58 / 27.43 (subset 6.99 / 13.64 / 22.48 / 27.71).

## 2026-12-16 ~19:30 — final comparison (cgm_analysis.py → outputs/tables/)
- Val (best epoch) PEM seeds 42/123/2026: 12.31 / 12.29 / 12.32; no-memory 13.31 / 13.31 / 13.35.
- Test, all 497,581 windows, 15/30/60/90 min [95 % CI of 30 min]: PEM ensemble 7.12 / **13.49** [13.05–13.95] / 21.70 /
  26.22; PEM per seed 30 min 13.53 / 13.55 / 13.54; no-memory ensemble 7.53 / 14.47 / 23.82 / 29.21; per-participant
  fine-tuned no-memory 7.38 / 13.97 / 22.71 / 27.65; LightGBM+memory 7.25 / 13.86 / 22.58 / 27.43; LSTM 7.95 / 15.26 /
  26.09 / 32.57; Chronos-2 12-h 8.12 / 15.62 / 26.30 / 32.85.
- Paired (PEM ens − comparator, 30 min; bootstrap CI; Wilcoxon, Holm): LSTM −1.78 [−1.93, −1.62], 95 % of
  participants better; Chronos-2 12-h −2.13; no-memory −0.98; fine-tuning −0.49 [−0.57, −0.40]; LightGBM+memory −0.38;
  all p_holm < 1e-4. 60 min: LSTM −4.39, no-memory −2.12, fine-tuning −1.02.
- Fixed subset (9,915 windows): PEM ens 6.88 / 13.30 / 21.58 / 26.47 vs TimesFM-2.5 full history 6.95 / 13.62 / 22.70 /
  28.11 (diff 30 min −0.32 [−0.48, −0.16], p_holm 3e-4, 59 % better; 60 min −1.12) and Chronos-2 full history 7.12 /
  13.65 / 22.41 / 27.60 (30 min −0.35, 60 min −0.83).
- Per-dataset 30 min: PEM ensemble lowest of all re-run methods on 10/10 datasets, and below the published
  GlucoFM-Bench full-shot LSTM (their best) on 10/10 (e.g. HUPA 15.83 vs 16.71, CGMacros 14.82 vs 16.37, ShT2 9.76 vs
  10.57; caveat: our persistence reproduction differs slightly from theirs).
- History ablation (pem_s42, nearest neighbours re-searched inside a recent window; first attempt that only masked
  neighbours chosen from the full history was invalid and discarded): last 0.5 / 1 / 3 d → 30 min 14.86 / 14.12 /
  13.73 (full history 13.53); 7 / 14 d → 13.59 / 13.56; 60 min 25.19 / 23.17 / 22.24 / 21.93 / 21.87 / 21.82.
- External UCHTT1DM (18 participants, ~4 d history): PEM ens 8.51 / 13.92 / 21.10 / 25.43; no-memory 8.82 / 14.70 /
  21.85 / 26.46; LSTM 9.46 / 16.09 / 27.81 / 35.09; TimesFM full 8.56 / 13.92 / 19.95 / 23.62; Chronos-2 full 8.47 /
  13.75 / 19.70 / 23.13 → PEM ties full-history TSFMs at 15/30 min, worse at 60/90 min (small cohort, short history,
  11/20 normoglycaemic participants).
- Attention mass 2-h / 6-h / daily = 0.57 / 0.17 / 0.27; 3.8 % on episodes < 1 d old; median attention-weighted age
  31 d (IQR 9–59).
- Latency (1 CPU thread, keys stored incrementally): 3.1 ms (median participant, 10 d memory), 36 ms (574 d memory).
- Ablations (val 30 min / test 15/30/60/90 min, seed 42; full PEM test 7.14 / 13.53 / 21.82 / 26.36):
  no daily 12.44 / 7.19 / 13.66 / 22.16 / 26.96; no 6-h set 12.36 / 7.15 / 13.55 / 21.87 / 26.42 (n.s. on test);
  no key residual 12.43 / 7.28 / 13.69 / 21.92 / 26.39; no time of day 12.44 / 7.19 / 13.59 / 21.90 / 26.49;
  population memory (others' episodes) 13.25 / 7.51 / 14.44 / 23.86 / 29.27 ≈ no memory (14.48) → personal memory is
  the active ingredient.
- Hypoglycaemia stratum (30 min): PEM 19.17 vs no-memory 20.47, LSTM 19.65, Chronos-2 12-h 16.54 → TSFMs better in
  hypoglycaemia (limitation).
- Kaggle notebook aslanammar/cgm-02-gpu-comparators (GPU T4×2, private input dataset aslanammar/cgm-forecast-proc =
  series.npz + subjects.csv + UCHTT1DM arrays): LSTM replica 4 horizons (planned seeds 42/123/2026, max 40 epochs,
  patience 8; actually run — see amendment A2 — seed 42 only, max 30 epochs, patience 6; val-selected), Chronos-2 and TimesFM-2.5 zero-shot with 12-h context on all test windows and full history (≤ 8,064
  points = 28 d) on the fixed subset (≤ 32 origins / participant, seed 2026), plus UCHTT1DM. These comparators are fixed
  a priori (no tuning on test), so their test numbers can be read before PEM is frozen without influencing PEM design.
- Jaeb public datasets (REPLACE-BG, WISDM …) require entering name/e-mail and accepting terms in a form → not used
  (would need the user's personal data); external validation = UCHTT1DM + leave-one-dataset-out.

## 2026-12-17 ~00:10 — leave-one-dataset-out (protocol E-LODO; configs outputs/configs/lodo_a/b.json)
- 10 held-out cohorts × {PEM, no-memory}, frozen configuration, seed 42, 8 epochs; training/validation without the
  held-out cohort, whose participants contribute memory only. Run 2026-12-16 18:57–21:33 (two sequential job lists).
- Analysis `notebooks/cgm_analysis_ext.py lodo` + `notebooks/lodo_summary.py` → outputs/tables/lodo_*.csv.
- Pooled test RMSE 15/30/60/90 min: LODO PEM 7.23 / 13.70 / 22.13 / 26.77; LODO no-memory 7.74 / 14.88 / 24.57 / 30.20
  (30 min diff −1.18 [−1.32, −1.06], 92 % of participants better); in-distribution PEM ensemble 7.12 / 13.49 / 21.70 /
  26.22 (cost of not seeing the cohort +0.21 at 30 min; +0.17 vs seed-matched pem_s42 13.53).
- LODO PEM < LODO no-memory in 10/10 cohorts at every horizon; at 30 min LODO PEM < in-distribution no-memory and
  LSTM in 10/10, < published GlucoFM-Bench LSTM in 9/10 (ShanghaiT1DM 11.07 vs 11.00), < per-participant fine-tuning
  overall (13.97) and in 9/10 cohorts.
- Manuscript: LODO_TEXT filled, Fig. 5b redrawn as a dot plot (legend no longer overlapped bars), UCHTT1DM paragraph now
  cites Table VI (was V), abstract shortened to 248 words (JBHI limit 250).

## 2026-12-17 ~06:00 — internal major revision (protocol A5; `notebooks/cgm_revision.py`, tables `outputs/tables/rev_*.csv`)
- Primary = seed mean (7.15 / 13.54 / 21.81 / 26.38); no memory 14.50 at 30 min (−0.96 [−1.06, −0.86]); fine-tuning
  seed-matched −0.44. PEM memory capped at 28 d on the TSFM subset 13.33 (full 13.35) vs TimesFM-2.5 13.62, Chronos-2
  13.65. Memory frozen at training end 13.65 (fine-tuning 13.97 seed-matched). Hypoglycaemia events, MARD, T1D subgroup,
  gain vs record length, time-of-day check and pooled published comparison added (see paper/response_to_internal_review.md).
- 3-seed ablations (configs outputs/configs/ablation_seeds.json, run 00:30–02:43): seed-matched Δ at 30 min — daily
  +0.14 [0.10, 0.17] (+0.38 at 60), key residual +0.13, time of day +0.06, 6-h set +0.02 (p_Holm 0.054; +0.09 at 60),
  population memory +0.88 vs PEM and +0.75 vs − daily (14.43 vs no memory 14.50).
- LSTM replica h=6 retrained on CPU to convergence (seed 123, ≤200 epochs, patience 15; 02:43–05:51; best val epoch 38
  of 53, val 14.16): test 15.19 vs 15.26 for the 30-epoch replica (−0.07 [−0.11, −0.03]); above the published LSTM in all
  10 cohorts (pooled 15.19 vs 14.38) → the epoch cap does not explain the gap; text corrected. PEM −1.65 [−1.81, −1.50].
