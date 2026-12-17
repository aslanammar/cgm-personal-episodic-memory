# Response to the internal review (2026-12-17)

Recommendation received: major revision. Every point was addressed in the manuscript (`PEM-CGM_JBHI_manuscript.docx`),
the supplement, the protocol (amendment A5) or the code; new numbers come from `notebooks/cgm_revision.py`
(tables `outputs/tables/rev_*.csv`). No frozen model was changed.

## Major comments

1. **Under-trained LSTM replica.** Agreed. The replica is now labelled "LSTM replica" everywhere and treated as
   secondary. The benchmark reference is the best value published for any GlucoFM-Bench model per cohort (Table IV,
   Fig. 3): PEM (seed mean) is below it in all ten cohorts, and 13.54 vs 14.35 mg/dL pooled (participant-weighted).
   The 30-min replica was also retrained to convergence on CPU (seed 123, ≤200 epochs, patience 15; best epoch 38 of 53):
   15.19 vs 15.26 mg/dL, still above the published LSTM in all ten cohorts (pooled 14.38), so the cap does not explain the
   gap; PEM −1.65 mg/dL (95% CI −1.81 to −1.50) vs the converged replica (`rev_lstm_converged*.csv`). The text no longer
   attributes the gap to the epoch cap.
2. **TSFMs did not get "the same history".** Agreed. PEM was re-run on the subset with its memory capped to the same
   most recent 8,064 samples (28 d): 13.33 mg/dL at 30 min (full memory 13.35, p = 0.17), still below TimesFM-2.5
   (−0.28, 95% CI −0.44 to −0.13) and Chronos-2 (−0.32) and by 0.74–1.03 mg/dL at 60 min; 15 min is a tie with
   TimesFM-2.5. Gap concatenation and the absence of time covariates in the TSFM context are now stated (III-B,
   limitation iv). "Given the same history" was removed from the Discussion.
3. **Ablation p-values reflect seed noise.** Agreed. All five ablations were retrained with seeds 123 and 2026 and are
   compared seed-matched; Table V reports the seed-mean difference, its CI, Holm-adjusted p and the per-seed
   differences. Daily analogues +0.14 mg/dL at 30 min (+0.38 at 60,
   +0.60 at 90; same sign for all seeds); analogue key residual +0.13 at 15/30 min; time of day +0.06 / +0.09 (30/60 min);
   6-h set n.s. at 15/30 min (p_Holm = 0.054) but +0.09/+0.10 at 60/90 min. All of these are small next to personal vs
   population memory (+0.88 at 30 min; population memory 14.43 vs no memory 14.50).
4. **Population-memory ablation confounded.** Agreed: it had no daily set. Table V now also compares it with
   "− daily analogues"; the pool (50,000 episodes) is larger than most personal pools, so the confound favours the
   population memory.
5. **Test information during development.** Disclosed in II-A, limitation (vi), protocol A5 and a correction note at
   the top of the experiment log.
6. **Protocol status and deviations.** "Pre-registered" → "pre-specified … not publicly registered". Primary estimate
   is now the seed mean (13.54 mg/dL); the ensemble is secondary. Lag definition and LSTM seeds are listed as
   deviations (A2, A5).
7. **Selective reporting (UCHTT1DM, hypoglycaemia).** III-F now gives all horizons and states that Chronos-2 full
   history was better at every horizon, the 12-h TSFMs at 60–90 min and persistence at 90 min. III-D states that PEM is
   worse than persistence, ridge and Chronos-2 in hypoglycaemia. Event metrics added (Table S4): PEM F1 67.1% (best of
   the local methods), PPV 85.3%, sensitivity 55.3% vs 64.9% for persistence; MARD 7.35%.
8. **Over-claims.** "Eleven cohorts" → ten; "four orders of magnitude" → "two to three orders … in our informal
   timing"; "fits on a phone or pump" → "small enough to consider … not tested"; "strongest single source" removed;
   "attention concentrates on the same clock time" → "about a quarter of its mass"; LODO renamed (unseen cohort, not
   new user).
9. **Comparator asymmetries.** (i) Memory frozen at the end of training: 13.65 mg/dL at 30 min (seed mean; growing memory 13.54),
   still below fine-tuning seed-matched (13.64 vs 13.97; −0.33, 95% CI −0.42 to −0.24; 72% better; 60 min −0.64). (ii) Fine-tuning compared
   seed-matched with PEM seed 42: −0.44 mg/dL (95% CI −0.53 to −0.36). Online fine-tuning was not run (stated as
   future work: PEM + fine-tuning complementary).
10. **Statistics.** T1D vs other cohorts (Table S5): T1D −0.80 mg/dL vs no memory (96% better), −0.39 vs fine-tuning.
    Holm family now excludes PEM's own seeds; secondary analyses labelled uncorrected; 0.1-mg/dL rounding of GPU
    results stated; clinical relevance paragraph added (6.6% at 30 min, 8.6% at 60 min).

## Minor comments
1. Time zones: checked (Table S8); local time cannot be verified for all cohorts; within-person retrieval is invariant
   to a constant offset — stated in limitation (v).
2. Daily analogues are 288 samples apart and kept only if the clock time matches ±10 min — stated in II-B.
3. III-C narrative rewritten with the correct per-cohort gains (Bris-T1D smallest).
4. Lag claim removed.
5. "Shared by all squared-error-trained models" removed.
6. Clarke: "pooled over windows" stated; designed for SMBG — limitation (viii).
7. LightGBM + memory uses only the 2-h set and default hyperparameters — stated.
8. No-memory network shares PEM's hyperparameters — stated.
9. Development text corrected (K=64, unfinished 28-analogue run).
10. References verified against Crossref/arXiv; authors added to [6], [12]–[14]; [11] author names corrected; [14] is a
    workshop paper; [22] full title; [7] no longer cited as a model.
11. Length: former Table VI moved to the supplement (Table S6); figure numbering fixed (former Fig. 8 → Fig. 7;
    training curves are Fig. S1 only).
12. Fig. 5a no-memory reference lines; Fig. 6a Chronos-2 bars; Fig. 2b PEM with 28-day memory; Fig. 3 best published.

## Factual inconsistencies
All 13 fixed: window counts (497,581 origins, 496,362 at 30 min); LSTM seeds/epochs (log, `cgm_gpu.py` header); log
line 4; Holm statement now true for the comparator family; persistence ≤2.1%; "published best" now the best of all
published models; AID label removed; UCHTT1DM values from the table with n per horizon; figure numbering; rendered
.docx rebuilt; lag definition (A5); primary estimate (A5).
