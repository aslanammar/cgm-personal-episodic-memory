# Study protocol — Gradient-free personalisation of CGM glucose forecasting with a personal episodic memory

Version 1.0 — written 2026-12-16, before any model was trained. Amendments are appended at the end with date and reason;
nothing above the amendment log is edited after training starts.

## 1. Background and problem
Short-horizon glucose forecasting from continuous glucose monitoring (CGM) underpins hypo-/hyperglycaemia alerts and
automated insulin delivery. The 2026 GlucoFM-Bench benchmark (Lu et al., arXiv 2606.06881; 15 CGM datasets, 12 open)
standardised the task: univariate CGM, 12-h context, 15/30/60/90-min horizons, per-participant chronological 80/20 split.
Its main findings: pre-trained time-series foundation models (TSFMs; Chronos-2, TimesFM-2.5) transfer well zero-shot, but
a task-trained LSTM (Martinsson et al. 2019) is best when training data are abundant (open-access 30-min RMSE 14.37 vs
15.26 for fine-tuned Chronos-2); errors remain largest in type 1 diabetes, post-meal periods and glycaemic extremes.
GlucoAgent (arXiv 2611.04126) showed that giving models the participant's *full* history instead of 12 h lowers RMSE
substantially (CGMacros four-horizon mean 27.7 → 23.8 mg/dL for Chronos-2), but its LLM agent costs ~95k tokens and
~3 min per forecast. GlyRAG (arXiv 2601.05353) retrieves similar training episodes with LLM-generated summaries and
per-participant models.

Gap: a cheap, learned mechanism that exploits each person's own long history (recurrent daily routines, personal
glucose dynamics) at inference time, without per-person gradient updates and without an LLM, has not been evaluated on a
multi-cohort benchmark, nor for cold-start transfer to cohorts never seen in training.

## 2. Hypothesis and method
H1: Glucose trajectories of one person recur (meals, sleep, insulin habits). Conditioning a forecaster on the futures of
the person's most similar past episodes ("analogues") — retrieved causally from that person's own history — reduces
forecast error relative to (a) the same network without memory, (b) the benchmark LSTM, (c) TSFMs given the same history.
H2: Because personalisation happens through memory lookup, not weights, the gain transfers to participants and cohorts
never seen in training (cold start), as long as some personal history is available.

Personal Episodic Memory forecaster (PEM):
- Episodes: every past origin τ of the same participant whose whole target window ends before the current origin t
  (τ + 18 ≤ t, strictly causal; at test time the memory holds the participant's training portion plus test data before t).
- Key: shape and level of the last 2 h before τ (values relative to the last value, plus the last value and recent
  slope) and time of day (sin/cos); Value: the future increments g(τ+k) − g(τ), k = 1..18.
- Retrieval: K nearest episodes (standardised Euclidean distance on keys) → analogue futures, distances, time-of-day gaps.
- Network: context encoder of the 12-h window + permutation-invariant set encoder over analogues (distance-aware
  attention pooling) + personal statistics from memory → 18-step increment forecast; one model for all horizons;
  MSE loss on all 18 steps (evaluation uses steps 3/6/12/18).
- Training: windows from the training portions of all participants; memory for a training query is built only from
  that participant's earlier training-portion episodes (same causal rule as at test time).

## 3. Data and splits
- GlucoFM-Bench open-access release (Hugging Face glucofmbench/GlucoFM-Bench): 11 datasets, 529 participants
  (UCHTT1DM not redistributed; controlled-access OhioT1DM, DiaTrend, T1DEXI not accessible to us).
- Benchmark split kept exactly: train = first 80 % of each participant's record, test = last 20 %.
- Development split: last 10 % of each participant's training portion (chronological) = validation; first 90 % = fitting.
  All design decisions, hyper-parameters, epochs and checkpoint selection use validation only.
- Windows: 5-min grid, step > 6 min = segment boundary, context 144 (12 h), targets at h = 3, 6, 12, 18 steps, built
  inside each partition (benchmark rule). Test evaluation stride 1 over all eligible test windows.
- Colas2019 has no test segment long enough for a 12-h context and is excluded from evaluation (as in the benchmark);
  its training data may be used for fitting.

## 4. Evaluation cohorts
- E-main: all eligible test windows of the 10 evaluable open datasets (in-distribution participants, future data).
- E-LODO (cold start, external): leave-one-dataset-out — model fitted on 10 datasets, tested on the held-out dataset's
  test portion; the held-out participants contribute only memory (their own past), never gradients.
- E-ext (if obtainable): an additional public CGM cohort not part of GlucoFM-Bench (e.g. UCHTT1DM or a Jaeb public
  dataset), evaluated with the same rules.

## 5. Endpoints
- Primary: RMSE at 30 min, per participant, then unweighted mean over participants (benchmark aggregation).
- Secondary: RMSE/MAE at 15/60/90 min; per-dataset RMSE; RMSE in hypo (<70), in-range, hyper (>180) strata;
  Clarke error grid zone A and A+B; time lag (shift maximising cross-correlation between forecast and truth).

## 6. Compared methods (identical windows and evaluation code)
- Persistence (last value); linear AR (ridge on the 12-h context, per horizon); LightGBM on context features.
- LSTM of the benchmark (Martinsson et al.: LSTM-256 → 512 → 256, Gaussian NLL, Adam 1e-3, batch 1024, stride-12
  windows, 90/10 early stopping) re-implemented in PyTorch.
- PEM backbone without memory (ablation "no memory"); PEM with population memory instead of personal memory;
  analogue (kNN) forecast alone; per-participant fine-tuning of the no-memory backbone (gradient personalisation).
- TSFMs zero-shot: Chronos-2 and TimesFM-2.5 (if they run on available hardware) with 12-h context and with long
  context (full available history up to the model limit), on a fixed random subset of test origins if full evaluation is
  computationally infeasible (all methods are then also reported on the same subset).
- Published benchmark numbers (GlucoFM-Bench Tables 2–4) are quoted as secondary context only, because our persistence
  reproduction differs slightly from theirs for some datasets.

## 7. Development discipline
- Test windows are evaluated only for configurations frozen on validation (log entry "FROZEN").
- Development with one seed; final comparison 3 seeds (42, 123, 2026), seed mean reported with per-seed spread;
  seed-ensemble reported separately.
- No information from the test portion enters training; memory at test time only contains data strictly before each
  forecast's target window starts being predicted (episodes with τ + 18 ≤ t).

## 8. Statistics
- 95 % CIs: participant-level bootstrap (2,000 resamples, stratified by dataset).
- Paired comparison PEM vs each comparator: Wilcoxon signed-rank on per-participant RMSE (benchmark convention), Holm
  correction; bootstrap CI of the mean paired difference.
- Ablations: memory size / history length available (1, 3, 7 days, all), K, key components (time of day, shape),
  personal vs population memory, set encoder vs simple analogue mean.

## 9. Reporting
TRIPOD+AI-oriented checklist. No result is reported that was not produced by the code in this folder; failed and
negative experiments stay in `experiment_log.md`.

## Amendment log
- A1 (2026-12-16, before any PEM test evaluation). Method components added during validation-only development: (i) a
  second analogue set retrieved with a 6-h key (K2=16); (ii) the analogue's 2-h key residual relative to the query as
  input features; (iii) "daily analogues" — the participant's episodes at the same clock time on each of the previous 7
  days (behavioural periodicity); (iv) dropout 0.2 and weight decay 1e-3. Participant-balanced loss, longer keys,
  K=64, hidden size 512, stride-1 training and 14/28 daily analogues were tried and rejected on validation
  (experiment_log.md). Final configuration frozen as logged ("FROZEN").
- A2 (2026-12-16). Comparator execution: the LSTM replica (Martinsson configuration) and TSFMs were run on a Kaggle T4
  GPU because CPU training of the LSTM took ~8 min/epoch; with the weekly GPU quota nearly exhausted, the LSTM was
  trained with one seed (42) and a 30-epoch cap (patience 6) instead of three seeds, and the TSFMs with full personal
  history were evaluated on the fixed subset defined in §6 (≤32 origins per participant). Chronos-2 with 12-h context
  was also evaluated on all test windows.
- A3 (2026-12-16). External data: Jaeb public datasets require submitting personal details in a download form, so they
  were not used; external validation = UCHTT1DM (downloaded from the authors' GitHub; evaluation only) and
  leave-one-dataset-out.
- A4 (2026-12-16). LightGBM with memory-summary features was added as a model-agnostic check of the memory effect.
- A5 (2026-12-17, after internal review; all test results of the frozen models already known). Deviations made
  explicit and analyses added, none of which changes the frozen PEM: (i) the primary estimate follows §7 (seed mean of
  per-participant RMSE); the seed ensemble, which earlier drafts headlined, is secondary. (ii) Temporal lag was computed
  as the shift minimising the mean squared distance between forecast and observed series, not by cross-correlation
  (§5). (iii) Added analyses: PEM with memory capped to the 28 days given to the TSFMs (subset); PEM with memory frozen
  at the end of the training portion; three seeds for every component ablation with seed-matched comparison;
  seed-matched comparison with fine-tuning; type 1 vs other cohorts; gain vs record length; hypoglycaemia detection
  (sensitivity, PPV, F1) and MARD; participant-weighted pooled comparison with the best published GlucoFM-Bench values;
  benchmark LSTM retrained on CPU to convergence for the 30-min horizon (seed 123, ≤200 epochs, patience 15).
  (iv) Disclosure: comparator test results were obtained while PEM was developed on validation data, so it was known
  before the freeze that long-context TSFMs were the strongest comparator. Log line 4 of experiment_log.md ("test
  numbers appear only after FROZEN") applies to PEM only.
