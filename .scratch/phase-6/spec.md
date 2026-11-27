# Phase 6: one-reading threshold alarms vs the pattern methods

Status: spec 2026-11-27. Rahul approved the idea ("yes threshold test").

## Why
Real plants mostly alarm on one reading at a time (high/low limits per tag). Our post claims the pattern methods (PCA and friends) watch all 52 readings together and can alarm while every single reading is still inside its own limit. We have never measured that. This phase measures it under the same rules as every other model.

## The baseline (decided)
- `thr-max`: for each of the 52 variables, mean and std from the `fit` normal training runs. Per sample, score = max over variables of |x_j - mean_j| / std_j. That is the same as giving every reading its own high and low limit at mean ± c·std, with one shared c.
- The limit (c) is set on the 100 `limit` normal runs with `evaluate.limit_for_far` at 1% (headline) and 5%, exactly like the other unsupervised models. So all readings together raise a false alarm on about 1 in 100 normal samples.
- No lags, no smoothing, no per-variable tuning. Plants use simpler limits than this, so this baseline is if anything generous to thresholds; say so in the notes.
- Unsupervised track. It goes in the same table as PCA, DPCA, Isolation Forest and the autoencoder.

## Scoring (existing rules, `src/evaluate.py`)
On `TEP_Faulty_Testing` and `TEP_FaultFree_Testing`, all runs, once: FDR per fault, detection delay (3-in-a-row rule, median plus share never detected), FAR, sustained-alarm rate on fault-free runs after sample 160, mean FDR with and without faults 3, 9, 15, train time, peak RAM. Rows appended to `results/scorecard.csv` as model `thr-max` (replace earlier `thr-max` rows on rerun).

## The comparison (new)
`results/phase-6/threshold_vs_pca.csv`, one row per fault, at the 1% limits:
- FDR and median delay for `thr-max`, `pca-spe`, `pca-t2` (PCA from `results/phase-2/pca.npz`; PCA rows must reproduce the scorecard values; assert it).
- Paired per run (same test run, both detectors): share of runs where PCA SPE alarms (3-in-a-row) earlier than `thr-max`, later, same time, and neither.
- The variable that crosses its limit first for `thr-max`, as the most common one over runs, with its real name from `src/variables.py`.

`results/phase-6/summary.md` in plain words: which faults PCA catches that thresholds miss or catch much later, which faults thresholds catch as well or better, the honest caveat (TEP's alarm limits in a real plant are set by engineers, not at 1% false alarms), and 3 numbers fit for a post.

One chart, `results/phase-6/figures/delay_threshold_vs_pca.png`: per fault, median delay of thresholds vs PCA SPE (faults neither detects marked). The title states the finding. Phone-readable.

## Critic changes adopted (2026-11-27, critic sonnet/medium: AGREE WITH CHANGES). These override the text above.
1. **Hidden-alarm measure (tests the post's actual claim).** Per fault, at 1% and 5%: (a) among post-onset PCA SPE alarm samples, the share where the threshold score is at or below its limit (every reading inside its own limit); (b) among PCA-detected runs, the share where every reading stays inside its limit at every sample up to and including PCA's detection sample. Add both columns to `threshold_vs_pca.csv` and lead `summary.md` with them.
2. **Second, stronger threshold: `thr-quant`.** Per-variable two-sided quantile limits from the `fit` runs at a common tail share p, with p searched so the combined FAR on the `limit` runs is 1% (and 5%). Scored and compared like `thr-max`; both in the CSV. Drop the word "generous" unless `thr-quant` supports it. The headline comparison uses whichever threshold is stronger (higher mean FDR without 3, 9, 15).
3. **Extra checks.** Assert no zero or NaN std. The "which reading alarmed" variable is taken at the threshold's detection sample (start of its first 3-in-a-row), not the first single crossing. Report the fault-free 3-in-a-row rate next to the delays for every detector.

## Deliverables
`src/threshold.py` (fit, score, first-crossing variable), `scripts/threshold_final.py`, `tests/test_threshold.py`, the results above.

## Acceptance
- Tests: the score equals max |z| on a hand-made example; the limit gives about 1% FAR on synthetic normal data; first-crossing variable correct on a hand-made run; the split uses `fit` for mean/std and `limit` for c (no other runs); no testing data used before final scoring.
- Full suite passes.
- FAR on `TEP_FaultFree_Testing` for `thr-max` at the 1% limit is between 0.5% and 2%; if not, stop and report.
- PCA rows in the comparison match `results/scorecard.csv` to 4 decimals.
- Peak RAM under 5 GB; runtime and machine recorded.
- Faults 3, 9, 15: FDR near 1%. Anything above 5% means suspect leakage: stop and report.

## Out of scope
Tuning per-variable limits, rate-of-change alarms, alarm deadbands, the messy-data test (later), changes to other models, the report in `results/report/` (a later edit), posting.
