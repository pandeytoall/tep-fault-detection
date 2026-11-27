# Phase 6: one reading at a time vs PCA

Question: does PCA alarm while every single reading is still inside its own limit, and does that make it catch faults
sooner than plain per-reading limits? Test set: all 500 runs of each fault in TEP_Faulty_Testing and all 500 runs of
TEP_FaultFree_Testing, scored once. Machine: laptop, Intel i5-1135G7, 7.7 GB RAM. Runtime 208 s, peak RAM 2.83 GB. The first
2 samples of every run are dropped from all counts, as for the PCA rows.

Two single-reading baselines, both fitted on the 330 `fit` runs and limited on the 100 `limit` runs (no lags, no
smoothing, no per-variable tuning). thr-max: every reading gets mean +- c std with one shared c. thr-quant: every reading
gets its own two-sided quantile limits at a common tail share p. Each limit is set so that all readings together raise a
false alarm on 1% of normal samples (5% in the CSV). The stronger one by mean FDR without faults 3, 9 and 15 is
single-reading limits (thr-max), 76.4% against 75.4%; every comparison below uses it, and the other is in
`threshold_vs_pca.csv`. thr-quant tail share p = 2.06e-04 (1%) and 1.24e-03 (5%).

## 1. Alarms hidden from the readings (the post's claim)

PCA SPE does sometimes alarm while every reading is inside its own limit. Over the 17 faults that anything detects
(not 3, 9, 15), at the 1% limits:
- In 13% of the runs PCA SPE detects (3 alarms in a row), every reading stayed inside its limit at every
  sample from the fault start up to and including PCA's detection sample. By fault it ranges from 0% to
  50%. Common (25% or more of runs): fault 16 (50%), fault 10 (45%), fault 13 (36%), fault 1 (29%), fault 8 (26%).
- 5% of PCA SPE's post-fault alarm samples have every reading inside its limit.
- At the 5% limits the same two numbers are 9% of detected runs and 7% of alarm
  samples; per fault, for both thresholds and both limits, they are in `threshold_vs_pca.csv`.
- Run by run, PCA SPE detects sooner than the limits in 34% of runs, later in 42%, and at the
  same sample in 24%. The most runs on any one fault that only PCA SPE detects: 1%; that only the
  limits detect: 12%.

| Fault | FDR PCA SPE | FDR limits | Median delay PCA SPE (min) | Median delay limits (min) | PCA alarm samples, all readings inside | PCA-detected runs, all readings inside | Runs: PCA sooner / same / PCA later |
|---|---|---|---|---|---|---|---|
| 1 | 100% | 100% | 15 | 21 | 0% | 29% | 85% / 12% / 3% |
| 2 | 98% | 99% | 57 | 45 | 0% | 2% | 6% / 7% / 87% |
| 3 | 1% | 1% | missed | missed | 97% | 16% | 5% / 0% / 34% |
| 4 | 100% | 100% | 12 | 9 | 0% | 0% | 1% / 33% / 66% |
| 5 | 15% | 28% | 15 | 9 | 21% | 0% | 0% / 5% / 94% |
| 6 | 100% | 100% | 9 | 9 | 0% | 0% | 0% / 100% / 0% |
| 7 | 100% | 100% | 9 | 9 | 0% | 0% | 0% / 100% / 0% |
| 8 | 92% | 97% | 66 | 69 | 1% | 26% | 63% / 13% / 25% |
| 9 | 1% | 1% | missed | missed | 97% | 13% | 3% / 0% / 35% |
| 10 | 33% | 38% | 168 | 249 | 44% | 45% | 67% / 4% / 28% |
| 11 | 60% | 78% | 36 | 27 | 8% | 0% | 1% / 9% / 90% |
| 12 | 95% | 98% | 33 | 27 | 1% | 0% | 4% / 6% / 90% |
| 13 | 94% | 94% | 129 | 135 | 1% | 36% | 73% / 8% / 19% |
| 14 | 92% | 100% | 12 | 9 | 0% | 0% | 3% / 28% / 69% |
| 15 | 1% | 1% | missed | missed | 97% | 13% | 4% / 0% / 39% |
| 16 | 26% | 19% | 114 | 228 | 65% | 50% | 73% / 6% / 21% |
| 17 | 92% | 90% | 99 | 99 | 3% | 3% | 36% / 38% / 26% |
| 18 | 94% | 94% | 150 | 148 | 0% | 9% | 68% / 18% / 15% |
| 19 | 9% | 18% | 710 | 346 | 82% | 3% | 30% / 1% / 69% |
| 20 | 54% | 46% | 138 | 144 | 21% | 25% | 68% / 15% / 18% |

Faults 3, 9 and 15 are near-undetectable for every method here (limits FDR 3 (1.1%), 9 (1.2%), 15 (1.4%), about the false alarm rate). Their
hidden-alarm shares, delays and first readings describe false alarms, not the faults.

## 2. Where PCA wins, where the limits win

- Detection rate (FDR), the 17 detectable faults: limits 76.4%, PCA SPE 73.7%, PCA T2 66.0%.
  PCA SPE higher by 5 points or more: fault 16 (+7 points), fault 20 (+7 points).
  The limits higher by 5 points or more: fault 5 (+13 points), fault 8 (+5 points), fault 10 (+5 points), fault 11 (+18 points), fault 14 (+8 points), fault 19 (+9 points).
- Median detection delay, faults both detect (17 faults): PCA SPE is 30+ min sooner on
  fault 10 (81 min), fault 16 (114 min). The limits are 30+ min sooner on fault 19 (363 min).
  The other 14 faults are within 30 min.

First reading to cross its limit (at the start of the limits' first 3 alarms in a row, most common over runs):
- fault 1: Compressor work (xmeas_20) (44% of detected runs)
- fault 2: Purge gas analysis, component B (xmeas_30) (70% of detected runs)
- fault 4: Reactor cooling water flow (xmv_10) (99% of detected runs)
- fault 5: Separator cooling water outlet temperature (xmeas_22) (100% of detected runs)
- fault 6: A feed flow (xmv_3) (50% of detected runs)
- fault 7: A and C feed (xmeas_4) (100% of detected runs)
- fault 8: Stripper pressure (xmeas_16) (44% of detected runs)
- fault 10: Stripper temperature (xmeas_18) (70% of detected runs)
- fault 11: Reactor cooling water flow (xmv_10) (86% of detected runs)
- fault 12: Separator cooling water outlet temperature (xmeas_22) (88% of detected runs)
- fault 13: Stripper pressure (xmeas_16) (68% of detected runs)
- fault 14: Reactor cooling water flow (xmv_10) (39% of detected runs)
- fault 16: Stripper steam flow (xmeas_19) (81% of detected runs)
- fault 17: Reactor cooling water outlet temperature (xmeas_21) (97% of detected runs)
- fault 18: Separator cooling water outlet temperature (xmeas_22) (91% of detected runs)
- fault 19: Recycle flow (xmeas_5) (59% of detected runs)
- fault 20: Compressor recycle valve (xmv_5) (95% of detected runs)

## 3. The honest caveats

- Equal false alarms per sample are not equal nuisance. On fault-free test runs, the share of 48-hour runs with at least one
  3-in-a-row alarm after sample 160 is 35% for the limits, 5% for PCA SPE and
  17% for PCA T2, at single-sample false alarm rates of 1.04%, 1.04%
  and 0.99%. Limit false alarms cluster in time much more.
- In a real plant, alarm limits are set by engineers around operating ranges, not at 1% false alarms across all 52 readings
  together. Ours are tuned to the same false alarm rate as PCA, which makes the comparison fair but is not what a plant does.
- thr-quant is not stronger than thr-max, so this phase gives no evidence that thr-max is "generous" to thresholds; do not say so.
- The stronger threshold was picked by its test-file mean FDR. That can only make the baseline stronger against PCA.
- The "all readings inside" run share counts samples after the fault start only; before it, about 1% false alarms per sample
  would swamp the measure. Random crossings after the start push the share down for slow faults.

## 4. Three numbers for a post (1% false alarm limits, test files)

1. On the 17 detectable faults, single-reading limits flag 76% of post-fault samples against 74% for PCA SPE.
2. In 13% of the runs PCA SPE catches, every reading was still inside its own limit when PCA raised the alarm (up to 50% on a single fault).
3. On normal data, single-reading limits give a sustained false alarm (3 in a row) in 35% of 48-hour runs; PCA SPE in 5%.
