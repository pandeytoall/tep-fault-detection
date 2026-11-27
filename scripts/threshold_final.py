"""Phase 6: one-reading-at-a-time threshold alarms (thr-max, thr-quant) against PCA, on the testing files, once.

Fits both threshold baselines on the `fit` runs of TEP_FaultFree_Training, sets their limits on the `limit` runs
(1% and 5% FAR, samples after L), then scores all 500 FaultFree_Testing runs and all 500 runs x 20 faults of
Faulty_Testing, one fault at a time. PCA comes from results/phase-2/pca.npz and its rows are re-derived and checked
against results/scorecard.csv. Writes the thr-* rows to results/scorecard.csv, results/phase-6/threshold_vs_pca.csv,
summary.md and figures/delay_threshold_vs_pca.png. Exits with code 3 (nothing written) if a stop condition fails.
Usage: .venv/Scripts/python scripts/threshold_final.py
"""
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import psutil

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import data, evaluate, mspc, prepare, split, threshold, variables  # noqa: E402

NORMAL, FAULTY = "TEP_FaultFree_Testing", "TEP_Faulty_Testing"
OUT = ROOT / "results" / "phase-6"
THR = list(threshold.SCORES)               # thr-max, thr-quant
PCA = ["pca-spe", "pca-t2"]
LEAK_BOUND_1PCT = 0.05                     # spec: FDR above 5% on faults 3, 9, 15 at the 1% limit = suspect leakage
SCORECARD_METRICS = ["fdr", "delay_median_min", "never_detected_share", "mean_fdr", "mean_fdr_excl_3_9_15", "far",
                     "sustained_rate"]


def score_all(frame, model, pca):
    """One frame per run set: ID columns, the threshold scores (and the reading behind each) and the PCA scores."""
    parts = []
    for chunk in mspc.run_chunks(frame):
        thr = model.score(chunk)
        p = pca.score(chunk)
        assert (thr[data.ID_COLUMNS].to_numpy() == p[data.ID_COLUMNS].to_numpy()).all()
        parts.append(thr.assign(pca_t2=p["t2"].to_numpy(), pca_spe=p["spe"].to_numpy()))
    return pd.concat(parts, ignore_index=True)


def view(scored, column, var=None):
    """ID columns plus `score` (and `var`) taken from one column of a scored frame, the shape evaluate.py reads."""
    out = scored[data.ID_COLUMNS].assign(score=scored[column].to_numpy())
    return out if var is None else out.assign(var=scored[var].to_numpy())


def compare_fault(scored, limits, pca_limits, onset):
    """Per-fault comparison pieces for one fault's scored runs: hidden alarms (1%, 5%), paired timing (1%), first variable."""
    pieces = {}
    spe = view(scored, "pca_spe")
    for m in THR:
        column, var = threshold.SCORES[m], threshold.VAR_COLUMNS[m]
        for name in ("1%", "5%"):
            pieces[("hidden", m, name)] = threshold.hidden_alarm_shares(
                spe, view(scored, column), pca_limits["spe"][name], limits[m][name], onset)
        pieces[("timing", m)] = threshold.paired_timing(spe, view(scored, column), pca_limits["spe"]["1%"],
                                                        limits[m]["1%"], onset)
        pieces[("var", m)] = threshold.detection_start_variable(view(scored, column, var), limits[m]["1%"], onset)
    return pieces


def pca_view(scored):
    """Score frame the way mspc.scorecard_rows reads it: ID columns plus t2 and spe."""
    return scored[data.ID_COLUMNS].assign(t2=scored["pca_t2"].to_numpy(), spe=scored["pca_spe"].to_numpy())


def check_pca_matches_scorecard(rows, scorecard):
    """The re-derived PCA rows equal the scorecard's PCA rows (every limit, every metric but time and RAM)."""
    new = pd.DataFrame(rows)
    new = new[~new["metric"].isin(["train_time_s", "peak_ram_gb"])]
    key = ["model", "limit_name", "metric", "fault"]
    old = scorecard[scorecard["model"].isin(PCA)]
    old = old[~old["metric"].isin(["train_time_s", "peak_ram_gb"])]
    merged = new.merge(old, on=key, how="outer", suffixes=("_new", "_old"), indicator=True)
    assert (merged["_merge"] == "both").all(), "PCA rows differ in shape from the scorecard"
    a, b = merged["value_new"].to_numpy(float), merged["value_old"].to_numpy(float)
    assert np.allclose(a, b, rtol=0, atol=5e-5, equal_nan=True), "PCA rows do not match results/scorecard.csv"
    assert np.allclose(merged["limit_value_new"], merged["limit_value_old"], rtol=1e-9)
    return len(merged)


def stop_conditions(df):
    """Messages for FAR outside its window or FDR on faults 3, 9, 15 above the leak bound, for the thr models."""
    problems = []
    for name in ("1%", "5%"):
        far, fdr = mspc.limit_tables(df, name)
        for m in THR:
            if (p := mspc.far_problem(far, m, name)):
                problems.append(p)
            worst = fdr.loc[list(evaluate.HARD_FAULTS), m].max()
            bound = LEAK_BOUND_1PCT if name == "1%" else far[m] + 0.05
            if worst > bound:
                problems.append(f"LEAK? {m} at {name}: max FDR on 3/9/15 = {worst:.3f} > {bound:.3f}")
    return problems


def tag_name(index):
    """'Reactor pressure (xmeas_7)' for a column index of data.VARIABLES."""
    tag = data.VARIABLES[int(index)]
    return f"{variables.VARIABLE_INFO[tag].name} ({tag})"


def comparison_table(all_rows, pieces):
    """results/phase-6/threshold_vs_pca.csv: one row per fault at the 1% limits, then overall rows.

    Per detector (thr-max, thr-quant, pca-spe, pca-t2): fdr_, delay_median_min_ and never_detected_share_ columns.
    Per threshold: PCA SPE against it, run by run (vs_<thr>_pca_earlier ... thr_only), hidden-alarm shares at 1% and
    5% (hidden_samples_, hidden_runs_) and the reading behind its detection (first_var_, first_var_share_).
    The last rows (fault = mean, mean_excl_3_9_15, far, sustained_rate) put the overall value in the fdr_ columns.
    """
    long = all_rows[all_rows["limit_name"] == "1%"]
    cols = {}
    for metric in ("fdr", "delay_median_min", "never_detected_share"):
        wide = long[long["metric"] == metric].pivot(index="fault", columns="model", values="value")
        for m in THR + PCA:
            cols[f"{metric}_{m}"] = wide[m]
    table = pd.DataFrame(cols)
    table.index = table.index.astype(int)
    stack = lambda key: pd.concat([p[key] for p in pieces])  # noqa: E731
    for m in THR:
        timing = stack(("timing", m))
        for c in timing.columns:
            table[f"vs_{m}_{c}"] = timing[c]
        for name in ("1%", "5%"):
            hidden = stack(("hidden", m, name))
            table[f"hidden_samples_{m}_{name}"] = hidden["hidden_samples_share"]
            table[f"hidden_runs_{m}_{name}"] = hidden["hidden_runs_share"]
            table[f"n_pca_alarm_samples_{name}"] = hidden["n_pca_alarm_samples"]
            table[f"n_pca_detected_runs_{name}"] = hidden["n_pca_detected_runs"]
        first = stack(("var", m)).dropna()
        counts = first.groupby(level=0).value_counts()
        top = counts.groupby(level=0).idxmax().map(lambda ix: ix[1])
        table[f"first_var_{m}"] = top.map(tag_name)
        table[f"first_var_share_{m}"] = counts.groupby(level=0).max() / counts.groupby(level=0).sum()
    table.index.name = "fault"
    table = table.reset_index().astype({"fault": str})
    overall = long[long["fault"].isna()].pivot(index="metric", columns="model", values="value")
    for label, metric in (("mean", "mean_fdr"), ("mean_excl_3_9_15", "mean_fdr_excl_3_9_15"), ("far", "far"),
                          ("sustained_rate", "sustained_rate")):
        table.loc[len(table), ["fault"] + [f"fdr_{m}" for m in THR + PCA]] = [label] + [overall.loc[metric, m] for m in THR + PCA]
    return table


# --- the readable outputs ------------------------------------------------------------------
FDR_GAP = 0.05          # FDR difference counted as "higher"
DELAY_GAP_MIN = 30      # median-delay difference (10 samples) counted as "sooner"
HIDDEN_COMMON = 0.25    # hidden-run share counted as "common"
MISSED = 0.5            # a detector "misses" a fault when it never detects more than this share of runs
HARD = [str(f) for f in evaluate.HARD_FAULTS]
FAULTS = [str(f) for f in range(1, 21)]


class Findings:
    """The numbers behind summary.md and the chart, read from the comparison table (1% limits, stronger threshold)."""

    def __init__(self, table, stronger):
        t = self.t = table.set_index("fault")
        s = self.s = stronger
        self.detectable = d = [f for f in FAULTS if f not in HARD]
        num = lambda column, rows=d: t.loc[rows, column].astype(float)  # noqa: E731
        self.delay = {m: t[f"delay_median_min_{m}"].astype(float).where(t[f"never_detected_share_{m}"].astype(float) <= MISSED)
                      for m in (s, "pca-spe")}
        both = [f for f in FAULTS if pd.notna(self.delay[s][f]) and pd.notna(self.delay["pca-spe"][f])]
        gap = {f: self.delay[s][f] - self.delay["pca-spe"][f] for f in both}  # > 0: PCA SPE sooner
        self.n_both = len(both)
        self.pca_sooner = pd.Series({f: g for f, g in gap.items() if g >= DELAY_GAP_MIN}, dtype=float)
        self.thr_sooner = pd.Series({f: -g for f, g in gap.items() if -g >= DELAY_GAP_MIN}, dtype=float)
        self.n_close = self.n_both - len(self.pca_sooner) - len(self.thr_sooner)
        fdr_gap = num(f"fdr_{s}") - num("fdr_pca-spe")  # > 0: threshold higher
        self.fdr_pca_higher = -fdr_gap[fdr_gap <= -FDR_GAP]
        self.fdr_thr_higher = fdr_gap[fdr_gap >= FDR_GAP]
        w_runs, w_samples = num("n_pca_detected_runs_1%"), num("n_pca_alarm_samples_1%")
        self.hidden_runs = (num(f"hidden_runs_{s}_1%") * w_runs).sum() / w_runs.sum()
        self.hidden_samples = (num(f"hidden_samples_{s}_1%") * w_samples).sum() / w_samples.sum()
        w5_runs, w5_samples = num("n_pca_detected_runs_5%"), num("n_pca_alarm_samples_5%")
        self.hidden_runs_5 = (num(f"hidden_runs_{s}_5%") * w5_runs).sum() / w5_runs.sum()
        self.hidden_samples_5 = (num(f"hidden_samples_{s}_5%") * w5_samples).sum() / w5_samples.sum()
        hr = num(f"hidden_runs_{s}_1%")
        self.hidden_common = hr[hr >= HIDDEN_COMMON].sort_values(ascending=False)
        self.hidden_range = (hr.min(), hr.max())
        self.pca_only_max = num(f"vs_{s}_pca_only").max()
        self.thr_only_max = num(f"vs_{s}_thr_only").max()
        self.pca_earlier, self.pca_later, self.same = (num(f"vs_{s}_{c}").mean() for c in ("pca_earlier", "pca_later", "same"))
        stat = lambda row: {m: float(t.loc[row, f"fdr_{m}"]) for m in THR + PCA}  # noqa: E731
        self.mean_excl, self.far, self.sustained = stat("mean_excl_3_9_15"), stat("far"), stat("sustained_rate")


def pct(v, digits=0):
    return f"{100 * float(v):.{digits}f}%"


def chart_title(f):
    return (f"Single-reading limits detect as fast as PCA on {f.n_close} of {f.n_both} faults;\n"
            f"PCA is 30+ min sooner on {len(f.pca_sooner)}, limits on {len(f.thr_sooner)} (1% false alarms)")


def plot_delay(f, path):
    """Dot plot, one row per fault: median detection delay of the stronger threshold and of PCA SPE (log scale)."""
    from src import style
    s = f.s
    colours = {s: style.OKABE_ITO["blue"], "pca-spe": style.OKABE_ITO["vermillion"]}
    fig, ax = style.new_figure(figsize=(8, 9.5), font_size=14)
    miss_x = 3000
    for i, fault in enumerate(FAULTS):
        d = {m: f.delay[m][fault] for m in (s, "pca-spe")}
        if all(pd.notna(v) for v in d.values()):
            ax.plot([d[s], d["pca-spe"]], [i, i], color="0.75", lw=2, zorder=1)
        for m, v in d.items():
            if pd.notna(v):
                ax.scatter([v], [i], color=colours[m], s=70, zorder=2)
            else:  # missed: an x on the right edge, the two detectors side by side
                ax.scatter([miss_x * (1.25 if m == "pca-spe" else 1.0)], [i], color=colours[m], marker="x", s=70, zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(6, 6000)
    ax.set_xticks([10, 30, 100, 300, 1000], ["10", "30", "100", "300", "1000"])
    ax.minorticks_off()
    ax.set_yticks(range(len(FAULTS)), [f"Fault {x}" for x in FAULTS])
    ax.invert_yaxis()
    ax.set_xlabel("Median minutes from fault start to alarm (log scale); x = missed")
    ax.text(0.97, 0.20, "Single-reading limits", color=colours[s], fontweight="bold", ha="right", transform=ax.transAxes)
    ax.text(0.97, 0.16, "PCA SPE", color=colours["pca-spe"], fontweight="bold", ha="right", transform=ax.transAxes)
    style.finish_figure(fig, ax, chart_title(f), path, title_size=14)


def fault_list(series, fmt):
    return ", ".join(f"fault {k} ({fmt(v)})" for k, v in series.items()) or "none"


def summary_text(f, limits, machine, skip, runtime, peak):
    t, s = f.t, f.s
    other = [m for m in THR if m != s][0]
    names = {"thr-max": "single-reading limits (thr-max)", "thr-quant": "quantile limits (thr-quant)"}
    p1, p5 = (-limits["thr-quant"][k] for k in ("1%", "5%"))

    def delay(m, fault):
        v = f.delay[m][fault]
        return "missed" if pd.isna(v) else f"{v:.0f}"

    rows = [f"| {k} | {pct(t.loc[k, 'fdr_pca-spe'])} | {pct(t.loc[k, f'fdr_{s}'])} | {delay('pca-spe', k)} | {delay(s, k)} | "
            f"{pct(t.loc[k, f'hidden_samples_{s}_1%'])} | {pct(t.loc[k, f'hidden_runs_{s}_1%'])} | "
            f"{pct(t.loc[k, f'vs_{s}_pca_earlier'])} / {pct(t.loc[k, f'vs_{s}_same'])} / {pct(t.loc[k, f'vs_{s}_pca_later'])} |"
            for k in FAULTS]
    reading = [f"- fault {k}: {t.loc[k, f'first_var_{s}']} ({pct(t.loc[k, f'first_var_share_{s}'])} of detected runs)"
               for k in f.detectable]
    hard = ", ".join(f"{h} ({pct(t.loc[h, f'fdr_{s}'], 1)})" for h in HARD)
    pts = lambda v: f"+{100 * v:.0f} points"  # noqa: E731
    mins = lambda v: f"{v:.0f} min"  # noqa: E731
    return f"""# Phase 6: one reading at a time vs PCA

Question: does PCA alarm while every single reading is still inside its own limit, and does that make it catch faults
sooner than plain per-reading limits? Test set: all 500 runs of each fault in TEP_Faulty_Testing and all 500 runs of
TEP_FaultFree_Testing, scored once. Machine: {machine}. Runtime {runtime:.0f} s, peak RAM {peak:.2f} GB. The first
{skip} samples of every run are dropped from all counts, as for the PCA rows.

Two single-reading baselines, both fitted on the 330 `fit` runs and limited on the 100 `limit` runs (no lags, no
smoothing, no per-variable tuning). thr-max: every reading gets mean +- c std with one shared c. thr-quant: every reading
gets its own two-sided quantile limits at a common tail share p. Each limit is set so that all readings together raise a
false alarm on 1% of normal samples (5% in the CSV). The stronger one by mean FDR without faults 3, 9 and 15 is
{names[s]}, {pct(f.mean_excl[s], 1)} against {pct(f.mean_excl[other], 1)}; every comparison below uses it, and the other is in
`threshold_vs_pca.csv`. thr-quant tail share p = {p1:.2e} (1%) and {p5:.2e} (5%).

## 1. Alarms hidden from the readings (the post's claim)

PCA SPE does sometimes alarm while every reading is inside its own limit. Over the 17 faults that anything detects
(not 3, 9, 15), at the 1% limits:
- In {pct(f.hidden_runs)} of the runs PCA SPE detects (3 alarms in a row), every reading stayed inside its limit at every
  sample from the fault start up to and including PCA's detection sample. By fault it ranges from {pct(f.hidden_range[0])} to
  {pct(f.hidden_range[1])}. Common ({pct(HIDDEN_COMMON)} or more of runs): {fault_list(f.hidden_common, pct)}.
- {pct(f.hidden_samples)} of PCA SPE's post-fault alarm samples have every reading inside its limit.
- At the 5% limits the same two numbers are {pct(f.hidden_runs_5)} of detected runs and {pct(f.hidden_samples_5)} of alarm
  samples; per fault, for both thresholds and both limits, they are in `threshold_vs_pca.csv`.
- Run by run, PCA SPE detects sooner than the limits in {pct(f.pca_earlier)} of runs, later in {pct(f.pca_later)}, and at the
  same sample in {pct(f.same)}. The most runs on any one fault that only PCA SPE detects: {pct(f.pca_only_max)}; that only the
  limits detect: {pct(f.thr_only_max)}.

| Fault | FDR PCA SPE | FDR limits | Median delay PCA SPE (min) | Median delay limits (min) | PCA alarm samples, all readings inside | PCA-detected runs, all readings inside | Runs: PCA sooner / same / PCA later |
|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

Faults 3, 9 and 15 are near-undetectable for every method here (limits FDR {hard}, about the false alarm rate). Their
hidden-alarm shares, delays and first readings describe false alarms, not the faults.

## 2. Where PCA wins, where the limits win

- Detection rate (FDR), the 17 detectable faults: limits {pct(f.mean_excl[s], 1)}, PCA SPE {pct(f.mean_excl['pca-spe'], 1)}, PCA T2 {pct(f.mean_excl['pca-t2'], 1)}.
  PCA SPE higher by {FDR_GAP * 100:.0f} points or more: {fault_list(f.fdr_pca_higher, pts)}.
  The limits higher by {FDR_GAP * 100:.0f} points or more: {fault_list(f.fdr_thr_higher, pts)}.
- Median detection delay, faults both detect ({f.n_both} faults): PCA SPE is {DELAY_GAP_MIN}+ min sooner on
  {fault_list(f.pca_sooner, mins)}. The limits are {DELAY_GAP_MIN}+ min sooner on {fault_list(f.thr_sooner, mins)}.
  The other {f.n_close} faults are within {DELAY_GAP_MIN} min.

First reading to cross its limit (at the start of the limits' first 3 alarms in a row, most common over runs):
{chr(10).join(reading)}

## 3. The honest caveats

- Equal false alarms per sample are not equal nuisance. On fault-free test runs, the share of 48-hour runs with at least one
  3-in-a-row alarm after sample 160 is {pct(f.sustained[s])} for the limits, {pct(f.sustained['pca-spe'])} for PCA SPE and
  {pct(f.sustained['pca-t2'])} for PCA T2, at single-sample false alarm rates of {pct(f.far[s], 2)}, {pct(f.far['pca-spe'], 2)}
  and {pct(f.far['pca-t2'], 2)}. Limit false alarms cluster in time much more.
- In a real plant, alarm limits are set by engineers around operating ranges, not at 1% false alarms across all 52 readings
  together. Ours are tuned to the same false alarm rate as PCA, which makes the comparison fair but is not what a plant does.
- thr-quant is not stronger than thr-max, so this phase gives no evidence that thr-max is "generous" to thresholds; do not say so.
- The stronger threshold was picked by its test-file mean FDR. That can only make the baseline stronger against PCA.
- The "all readings inside" run share counts samples after the fault start only; before it, about 1% false alarms per sample
  would swamp the measure. Random crossings after the start push the share down for slow faults.

## 4. Three numbers for a post (1% false alarm limits, test files)

1. On the 17 detectable faults, single-reading limits flag {pct(f.mean_excl[s])} of post-fault samples against {pct(f.mean_excl['pca-spe'])} for PCA SPE.
2. In {pct(f.hidden_runs)} of the runs PCA SPE catches, every reading was still inside its own limit when PCA raised the alarm (up to {pct(f.hidden_range[1])} on a single fault).
3. On normal data, single-reading limits give a sustained false alarm (3 in a row) in {pct(f.sustained[s])} of 48-hour runs; PCA SPE in {pct(f.sustained['pca-spe'])}.
"""


def write_outputs(rows, pca_rows, pieces, limits, machine, skip, runtime, peak):
    """threshold_vs_pca.csv, summary.md and the chart, from the scored rows and the per-fault comparison pieces."""
    table = comparison_table(pd.DataFrame(rows + [r for r in pca_rows if r["limit_name"] in ("1%", "5%")]), pieces)
    table.round(4).to_csv(OUT / "threshold_vs_pca.csv", index=False)
    means = table.set_index("fault").loc["mean_excl_3_9_15", [f"fdr_{m}" for m in THR]].astype(float)
    findings = Findings(table, means.idxmax().removeprefix("fdr_"))
    (OUT / "summary.md").write_text(summary_text(findings, limits, machine, skip, runtime, peak), encoding="utf-8")
    plot_delay(findings, OUT / "figures" / "delay_threshold_vs_pca.png")
    return findings


def main():
    t0 = time.perf_counter()
    machine = prepare.machine_label(prepare.cpu_name(), psutil.virtual_memory().total)
    sp = split.load_split()
    pca = mspc.PCAMonitor.load(data.PCA_MODEL)
    assert pca.lags == 0 and pca.limits is not None
    skip = mspc.PCAMonitor.load(data.RESULTS_2 / "dpca.npz").lags  # the L every phase-2 row drops (see mspc_final.py)
    pca_limits, onset = pca.limits, data.onset_for(FAULTY)

    model, limits = threshold.fit_on_training(sp, skip=skip)
    train_time = model.fit_seconds
    print(f"machine: {machine}\nL (samples dropped from every count) = {skip}; fit {model.fit_seconds:.2f} s")
    print("limits:", {m: {k: round(v, 4) for k, v in d.items()} for m, d in limits.items()})
    print("thr-quant tail share p (both tails together): " + ", ".join(f"{k} {-v:.3e}" for k, v in limits["thr-quant"].items()))

    normal = score_all(data.load_runs(NORMAL, range(1, 501)), model, pca)
    assert normal["simulationRun"].nunique() == 500 and (normal["faultNumber"] == 0).all()
    faulty, pieces = [], []
    for fault in range(1, 21):
        frame = data.load_runs(FAULTY, range(1, 501), faults=[fault])
        assert frame["simulationRun"].nunique() == 500 and (frame["faultNumber"] == fault).all()
        scored = score_all(frame, model, pca)
        del frame
        pieces.append(compare_fault(scored, limits, pca_limits, onset))
        faulty.append(scored)
    faulty = pd.concat(faulty, ignore_index=True)
    print(f"scored {len(faulty):,} faulty and {len(normal):,} fault-free test rows; peak RAM so far "
          f"{prepare.peak_ram_gb():.2f} GB")

    # --- scorecard rows: thr models and the PCA rows used to check against the existing scorecard -------------
    meta = dict(machine=machine, split_file=split.SPLIT_FILE, train_time_s=train_time, peak_ram_gb=float("nan"))
    rows = []
    for m in THR:
        for name, limit in limits[m].items():
            rows += evaluate.model_rows(m, "unsupervised", name, limit, view(faulty, threshold.SCORES[m]),
                                        view(normal, threshold.SCORES[m]), onset, skip, onset, **meta)
    pca_rows = mspc.scorecard_rows("pca", pca_view(faulty), pca_view(normal), pca_limits, onset, skip, after=onset, **meta)
    scorecard = pd.read_csv(evaluate.DEFAULT_SCORECARD, dtype={"model": str, "limit_name": str})
    n_checked = check_pca_matches_scorecard(pca_rows, scorecard)
    print(f"PCA rows re-derived and equal to results/scorecard.csv: {n_checked} values")
    peak = prepare.peak_ram_gb()
    for r in rows:
        if r["metric"] == "peak_ram_gb":
            r["value"] = peak

    df = pd.DataFrame(rows)
    problems = stop_conditions(df)
    for name in ("1%", "5%"):
        far, fdr = mspc.limit_tables(df, name)
        print(f"test FAR at {name}: " + ", ".join(f"{m} {far[m]:.4f}" for m in THR))
        print(f"FDR on faults 3, 9, 15 at {name}:\n" + fdr.loc[list(evaluate.HARD_FAULTS), THR].round(4).to_string())
    for p in problems:
        print("CHECK FAILED:", p)
    if problems:
        print(prepare.runtime_line(t0))
        sys.exit(3)

    evaluate.write_scorecard(rows, evaluate.DEFAULT_SCORECARD)
    OUT.mkdir(parents=True, exist_ok=True)
    write_outputs(rows, pca_rows, pieces, limits, machine, skip, time.perf_counter() - t0, prepare.peak_ram_gb())
    print(prepare.runtime_line(t0))


if __name__ == "__main__":
    main()
