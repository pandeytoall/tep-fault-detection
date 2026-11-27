"""One-reading-at-a-time alarms: every variable gets its own high and low limit (phase 6).

Rules: .scratch/phase-6/spec.md. Frames hold faultNumber, simulationRun, sample plus the variable columns.
Two baselines, both fitted on the normal `fit` runs only and both with no lags and no smoothing:
- thr-max: score = max over variables of |x - mean| / std. An alarm is score > c, the same as the limits
  mean +- c * std on every reading with one shared c.
- thr-quant: per-variable two-sided quantile limits of the fit runs at a common tail share p.
The one shared number (c, or p) is set on the held-back `limit` normal runs so that all readings together
raise a false alarm on the target share of normal samples.
"""
import time

import numpy as np
import pandas as pd

from src import data, evaluate, split as split_module
from src.data import ID_COLUMNS, VARIABLES

NORMAL_TRAINING = "TEP_FaultFree_Training"
SCORES = {"thr-max": "max_score", "thr-quant": "quant_score"}  # model name -> its score column in ThresholdModel.score
VAR_COLUMNS = {"thr-max": "max_var", "thr-quant": "quant_var"}


def max_abs_z(z):
    """(largest |z| per row, column index of it) for an (n, k) array."""
    a = np.abs(z)
    var = a.argmax(axis=1)
    return a[np.arange(len(a)), var], var


class ThresholdModel:
    """Scaler (mean, sample std) of the normal fit runs and the two scores built on it."""

    def __init__(self, variables=None):
        self.variables = list(VARIABLES if variables is None else variables)

    def fit(self, frame):
        """Fit on fault-free runs (faultNumber 0 only). Returns self; the seconds it took are in fit_seconds."""
        t0 = time.perf_counter()
        if (frame["faultNumber"] != 0).any():
            raise ValueError("fit needs normal runs only (faultNumber 0)")
        x = frame[self.variables].to_numpy(dtype=np.float64)
        self.mean = x.mean(axis=0)
        self.std = x.std(axis=0, ddof=1)
        bad = ~np.isfinite(self.std) | (self.std == 0) | ~np.isfinite(self.mean)
        if bad.any():
            raise ValueError("zero, NaN or infinite std or mean: " + ", ".join(np.array(self.variables)[bad]))
        self._sorted = np.sort(x, axis=0)
        self.fit_seconds = time.perf_counter() - t0
        return self

    def quantile_limits(self, p):
        """(lo, hi) per variable: the two-sided quantile limits of the fit rows with a tail share p/2 on each side.

        lo is the lowest fit value with at least p/2 of the fit rows at or below it, hi the highest with at least
        p/2 at or above it. A reading alarms when it lies outside [lo, hi].
        """
        n = len(self._sorted)
        m = int(np.ceil(p / 2 * n - 1e-9))  # fit rows needed in a tail
        m = max(m, 1)
        return self._sorted[m - 1].copy(), self._sorted[n - m].copy()

    def _tail_share(self, x):
        """(n, k) two-sided tail share of every reading in the fit rows: 2 * min(share <= x, share >= x)."""
        n = len(self._sorted)
        share = np.empty(x.shape)
        for j in range(x.shape[1]):
            col = self._sorted[:, j]
            below = np.searchsorted(col, x[:, j], side="right") / n
            above = (n - np.searchsorted(col, x[:, j], side="left")) / n
            share[:, j] = 2 * np.minimum(below, above)
        return share

    def score(self, frame):
        """DataFrame faultNumber, simulationRun, sample, max_score, max_var, quant_score, quant_var.

        Sorted by run and sample. quant_score = -(smallest tail share over the readings), so an alarm at tail
        share p is quant_score > -p. *_var is the column index of the reading behind the score; for quant ties
        (several readings outside the fit range) it is the one with the largest |z|.
        """
        frame = frame.sort_values(ID_COLUMNS, kind="stable")
        ids = frame[ID_COLUMNS].reset_index(drop=True)
        z = (frame[self.variables].to_numpy(dtype=np.float64) - self.mean) / self.std
        ids["max_score"], ids["max_var"] = max_abs_z(z)
        share = self._tail_share(frame[self.variables].to_numpy(dtype=np.float64))
        smallest = share.min(axis=1)
        ids["quant_score"] = -smallest
        ids["quant_var"] = np.where(share == smallest[:, None], np.abs(z), -1.0).argmax(axis=1)
        return ids


def alarm_limits(limit_scores, far_targets):
    """{model: {limit name: score limit}} from the scored held-back normal runs, via evaluate.limit_for_far.

    For thr-quant the score limit is -p, so p = -limit is the common two-sided tail share of the quantile limits.
    """
    return {model: {name: evaluate.limit_for_far(limit_scores[column], far) for name, far in far_targets.items()}
            for model, column in SCORES.items()}


def fit_on_training(split, far_targets=None, load=data.load_runs, variables=None, skip=0):
    """(fitted ThresholdModel, limits). Mean, std and quantiles come from the `fit` runs of the normal training
    file, the limits from the samples after `skip` of its `limit` runs. No other run is read: no faulty and no
    testing data."""
    far_targets = {"1%": 0.01, "5%": 0.05} if far_targets is None else far_targets
    model = ThresholdModel(variables).fit(load(NORMAL_TRAINING, split_module.ids("fit", split)))
    limit_scores = model.score(load(NORMAL_TRAINING, split_module.ids("limit", split)))
    return model, alarm_limits(limit_scores[limit_scores["sample"] > skip], far_targets)


# --- reading the alarms: which reading, and what PCA sees that the readings do not ------------------------
def _aligned(pca, thr):
    """(pca, thr) sorted by run and sample; raises if they do not hold the same runs and samples."""
    pca = pca.sort_values(ID_COLUMNS, kind="stable").reset_index(drop=True)
    thr = thr.sort_values(ID_COLUMNS, kind="stable").reset_index(drop=True)
    if len(pca) != len(thr) or not (pca[ID_COLUMNS].to_numpy() == thr[ID_COLUMNS].to_numpy()).all():
        raise ValueError("the PCA and threshold frames must hold the same runs and samples")
    return pca, thr


def detection_start_variable(frame, limit, onset):
    """Per faulty run: column index of the reading behind the score at the start of the first 3-in-a-row after onset.

    `frame` has ID columns, score and var (the reading index behind each score). NaN where the run is never
    detected. Series indexed by (faultNumber, simulationRun).
    """
    third = evaluate.detection_samples(frame, limit, onset)
    start = (third - (evaluate.IN_A_ROW - 1)).dropna().astype(int)
    keyed = frame.set_index(["faultNumber", "simulationRun", "sample"])["var"]
    index = pd.MultiIndex.from_arrays([start.index.get_level_values(0), start.index.get_level_values(1), start.to_numpy()])
    got = pd.Series(keyed.reindex(index).to_numpy(), index=start.index)
    return got.reindex(third.index)


def hidden_alarm_shares(pca, thr, pca_limit, thr_limit, onset):
    """Per fault, how often PCA alarms while every reading is inside its own limit. Frames: ID columns plus score.

    hidden_samples_share: among post-onset samples where PCA alarms, the share where the threshold score is at or
    below its limit. hidden_runs_share: among runs PCA detects (3 in a row), the share where the threshold score
    stays at or below its limit at every sample after onset up to and including PCA's detection sample.
    """
    pca, thr = _aligned(pca, thr)
    post = (pca["faultNumber"] > 0) & (pca["sample"] > onset)
    alarm = post & (pca["score"] > pca_limit)
    quiet = thr["score"] <= thr_limit
    by_fault = pca["faultNumber"]
    samples = pd.DataFrame({"n_pca_alarm_samples": alarm.groupby(by_fault).sum(),
                            "hidden_samples_share": (quiet & alarm).groupby(by_fault).sum() / alarm.groupby(by_fault).sum()})
    detect = evaluate.detection_samples(pca, pca_limit, onset).rename("detect")
    rows = pca[ID_COLUMNS].join(detect, on=["faultNumber", "simulationRun"])
    crossed = (post & (rows["sample"] <= rows["detect"]) & ~quiet).groupby([by_fault, pca["simulationRun"]]).any()
    detected = detect.dropna().index
    runs = pd.DataFrame({"n_pca_detected_runs": pd.Series(1, index=detected).groupby(level=0).sum(),
                         "hidden_runs_share": (~crossed.reindex(detected)).groupby(level=0).mean()})
    return samples.join(runs).loc[lambda d: d.index > 0]


def paired_timing(pca, thr, pca_limit, thr_limit, onset):
    """Per fault, run by run on the same test run: share where PCA detects earlier, later, at the same sample, or
    neither detects. pca_only / thr_only: only that detector ever detects the run (they are inside earlier / later)."""
    pca, thr = _aligned(pca, thr)
    t_pca = evaluate.detection_samples(pca, pca_limit, onset)
    t_thr = evaluate.detection_samples(thr, thr_limit, onset)
    earlier = t_pca.notna() & (t_thr.isna() | (t_pca < t_thr))
    later = t_thr.notna() & (t_pca.isna() | (t_thr < t_pca))
    same = t_pca.notna() & (t_pca == t_thr)
    table = pd.DataFrame({"pca_earlier": earlier, "pca_later": later, "same": same,
                          "neither": t_pca.isna() & t_thr.isna(),
                          "pca_only": t_pca.notna() & t_thr.isna(), "thr_only": t_thr.notna() & t_pca.isna()})
    return table.groupby(level=0).mean()
