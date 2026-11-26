"""Real PCA SPE traces for the announcement animation: seed-42 run draw, run checks, trace record.

Uses the repo's own scorer (src/evaluate.py): an alarm is spe > limit, a sustained alarm is the third sample of the
first 3-in-a-row entirely after onset, delay = (that sample - onset) x 3 minutes. Samples are 1-based; the
`spe` list in a trace record is 0-based, so list index i is sample i + 1.
"""
import numpy as np

from src import evaluate

SEED = 42
N_RUNS = 500


def draw_order(seed=SEED, n_runs=N_RUNS):
    """Run IDs 1..n_runs in the order the seed-42 draws are taken (same permutation style as src/split.py)."""
    return [int(r) for r in np.random.default_rng(seed).permutation(np.arange(1, n_runs + 1))]


def score_run(frame, limit, onset):
    """Alarm facts of one run (columns faultNumber, simulationRun, sample, spe) with the repo's alarm rule."""
    scored = frame.assign(score=frame["spe"])
    delay = evaluate.detection_delay(scored, limit, onset)["delay_median_min"].iloc[0]
    post = scored[scored["sample"] > onset]
    detected = not np.isnan(delay)
    return {
        "delay_min": float(delay) if detected else None,
        "sustained_alarm_sample": int(onset + round(delay / evaluate.MINUTES_PER_SAMPLE)) if detected else None,
        "exceed_count_post_onset": int((post["score"] > limit).sum()),
        "n_post": int(len(post)),
    }


def fault1_rejection(result, target_min):
    """Why a fault-1 run is not acceptable (delay differs from the target), or None."""
    delay = result["delay_min"]
    if delay is None:
        return "fault 1: no sustained alarm after onset"
    if delay != target_min:
        return f"fault 1: delay {delay} min, target {target_min} min"
    return None


def fault3_rejection(result, n_post, window):
    """Why a fault-3 run is not acceptable, or None. `window` = (low, high) share of post-onset samples above the limit."""
    if result["sustained_alarm_sample"] is not None:
        return f"fault 3: sustained alarm at sample {result['sustained_alarm_sample']}"
    count = result["exceed_count_post_onset"]
    low, high = window[0] * n_post, window[1] * n_post
    if not low <= count <= high:
        return f"fault 3: {count} post-onset exceedances, outside {low:g}-{high:g} ({window[0]:.1%}-{window[1]:.1%} of {n_post})"
    return None


def trace_record(frame, run_id, limit, onset):
    """JSON-ready record of one run: whole run, 0-based indexes into `spe`."""
    frame = frame.sort_values("sample")
    spe = frame["spe"].to_numpy(dtype=float)
    result = score_run(frame, limit, onset)
    alarm = result["sustained_alarm_sample"]
    return {
        "run_id": int(run_id),
        "onset_index": int(onset),  # first faulty sample: index 160 = sample 161 (last normal sample is 160)
        "sample_interval_min": evaluate.MINUTES_PER_SAMPLE,
        "window": {"first_sample": int(frame["sample"].iloc[0]), "last_sample": int(frame["sample"].iloc[-1])},
        "spe": [float(v) for v in spe],
        "limit": float(limit),
        "exceed": [bool(v) for v in spe > limit],
        "exceed_count_post_onset": result["exceed_count_post_onset"],
        "sustained_alarm_index": None if alarm is None else alarm - 1,
        "delay_min": result["delay_min"],
    }
