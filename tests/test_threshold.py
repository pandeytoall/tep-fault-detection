"""Phase 6 tests for src/threshold.py on synthetic data (no parquet).

Samples are 1-based; frames carry faultNumber, simulationRun, sample and the variable columns.
"""
import numpy as np
import pandas as pd
import pytest

from src import threshold

VARS3 = ["v1", "v2", "v3"]


def _frame(values, runs=1, fault=0, variables=VARS3):
    """Rows of `values` (n x k) split evenly into `runs` runs, samples 1..n/runs."""
    values = np.asarray(values, dtype=float)
    per = len(values) // runs
    out = pd.DataFrame(values, columns=variables)
    out.insert(0, "sample", np.tile(np.arange(1, per + 1), runs))
    out.insert(0, "simulationRun", np.repeat(np.arange(1, runs + 1), per))
    out.insert(0, "faultNumber", fault)
    return out


def _fit_by_hand():
    """Fit rows with mean (2, 13, 0) and sample std (2, 3, 1) per variable."""
    return _frame([[0, 10, -1], [2, 13, 0], [4, 16, 1]])


# --- fit and the max |z| score -----------------------------------------------------
def test_fit_takes_mean_and_sample_std_of_the_fit_rows():
    model = threshold.ThresholdModel(VARS3).fit(_fit_by_hand())
    np.testing.assert_allclose(model.mean, [2, 13, 0])
    np.testing.assert_allclose(model.std, [2, 3, 1])


def test_score_is_the_largest_absolute_z_and_names_its_variable():
    model = threshold.ThresholdModel(VARS3).fit(_fit_by_hand())
    # z = (3, -1, -2) and (0, -3, -2.5)
    scores = model.score(_frame([[8, 10, -2], [2, 4, -2.5]]))
    np.testing.assert_allclose(scores["max_score"], [3.0, 3.0])
    assert list(scores["max_var"]) == [0, 1]
    assert list(scores["sample"]) == [1, 2]


def test_fit_refuses_faulty_runs():
    with pytest.raises(ValueError, match="normal"):
        threshold.ThresholdModel(VARS3).fit(_frame(np.zeros((4, 3)), fault=3))


def test_fit_refuses_a_zero_std_variable():
    flat = _fit_by_hand().assign(v2=5.0)
    with pytest.raises(ValueError, match="v2"):
        threshold.ThresholdModel(VARS3).fit(flat)


def test_fit_refuses_nan_in_the_fit_rows():
    bad = _fit_by_hand()
    bad.loc[1, "v3"] = np.nan
    with pytest.raises(ValueError, match="v3"):
        threshold.ThresholdModel(VARS3).fit(bad)


# --- the quantile baseline -----------------------------------------------------------
def _ten():
    """One variable with fit values 1..10, so the share of fit rows at or below x is x / 10."""
    return _frame(np.arange(1, 11, dtype=float).reshape(-1, 1), variables=["v"])


def test_quant_score_is_minus_the_smallest_two_sided_tail_share():
    model = threshold.ThresholdModel(["v"]).fit(_ten())
    x = _frame([[0.5], [1], [2], [5], [9], [10.5]], variables=["v"])
    # tail share = 2 * min(share of fit rows <= x, share of fit rows >= x); outside the fit range it is 0
    np.testing.assert_allclose(model.score(x)["quant_score"], [0.0, -0.2, -0.4, -1.0, -0.4, 0.0], atol=1e-12)


def test_quant_limits_by_hand_and_the_alarm_rule_agree():
    model = threshold.ThresholdModel(["v"]).fit(_ten())
    lo, hi = model.quantile_limits(0.3)  # 0.15 in each tail: the lowest fit value with at least 15% below is 2
    assert (lo[0], hi[0]) == (2.0, 9.0)
    x = _frame([[1.5], [2], [9], [9.5]], variables=["v"])
    alarm = model.score(x)["quant_score"].to_numpy() > -0.3
    assert list(alarm) == [True, False, False, True]


def test_quant_alarm_equals_outside_the_explicit_limits_on_random_data():
    rng = np.random.default_rng(0)
    model = threshold.ThresholdModel(VARS3).fit(_frame(rng.normal(size=(2000, 3)) * [1, 5, 0.1]))
    test = _frame(rng.normal(size=(3000, 3)) * [1.2, 5, 0.1])
    for p in (0.002, 0.05, 0.3):
        lo, hi = model.quantile_limits(p)
        x = test[VARS3].to_numpy()
        explicit = ((x < lo) | (x > hi)).any(axis=1)
        np.testing.assert_array_equal(model.score(test)["quant_score"].to_numpy() > -p, explicit)


def test_quant_var_is_the_most_extreme_reading_and_ties_go_to_the_larger_z():
    model = threshold.ThresholdModel(VARS3).fit(_fit_by_hand())
    # v1 and v2 are both outside the fit range (tail share 0); v2 is 4.0 std away, v1 only 3.0
    scores = model.score(_frame([[8, 25, 0], [5, 13, 0]]))
    assert list(scores["quant_var"]) == [1, 0]  # row 2: only v1 is outside the fit range


# --- limits and the run split -------------------------------------------------------------
def _normal_runs(rng, runs, offset=0.0, scale=1.0, first_run=1):
    x = rng.normal(size=(runs * 500, 6)) * scale + offset
    out = _frame(x, runs=runs, variables=[f"v{i}" for i in range(6)])
    out["simulationRun"] += first_run - 1
    return out


def test_limits_give_about_the_target_false_alarm_share_on_fresh_normal_data():
    rng = np.random.default_rng(1)
    variables = [f"v{i}" for i in range(6)]
    model = threshold.ThresholdModel(variables).fit(_normal_runs(rng, 60))  # a fine tail-share grid
    limits = threshold.alarm_limits(model.score(_normal_runs(rng, 60, first_run=100)), {"1%": 0.01, "5%": 0.05})
    fresh = model.score(_normal_runs(rng, 100, first_run=200))
    for name, column in threshold.SCORES.items():
        for label, target in (("1%", 0.01), ("5%", 0.05)):
            rate = float((fresh[column] > limits[name][label]).mean())
            assert target * 0.7 < rate < target * 1.3, (name, label, rate)


def test_the_limit_comes_from_the_limit_runs_and_the_scaler_from_the_fit_runs_only():
    rng = np.random.default_rng(2)
    variables = [f"v{i}" for i in range(6)]
    calls = []

    def fake_load(name, runs, **kwargs):
        calls.append((name, list(runs), kwargs))
        if list(runs) == [1, 2, 3, 4]:  # the fit runs
            return _normal_runs(rng, 4, offset=0.0)
        return _normal_runs(rng, 2, offset=0.0, scale=3.0, first_run=10)  # the limit runs: 3x wider

    split = {"groups": {"fit": [1, 2, 3, 4], "limit": [10, 11]}}
    model, limits = threshold.fit_on_training(split, load=fake_load, variables=variables)
    assert [(c[0], c[1]) for c in calls] == [("TEP_FaultFree_Training", [1, 2, 3, 4]),
                                            ("TEP_FaultFree_Training", [10, 11])]
    assert abs(model.mean).max() < 0.2
    assert 0.8 < model.std.min() and model.std.max() < 1.2  # not 3 (the limit runs' spread)
    assert limits["thr-max"]["1%"] > 6.0        # c measured on the wide limit runs, not on the fit runs
    assert set(limits) == {"thr-max", "thr-quant"} and set(limits["thr-max"]) == {"1%", "5%"}


# --- detection sample, the variable behind it, and the PCA comparison ------------------------
ONSET, LIMIT, N = 5, 1.0, 12


def _scored(fault, run, alarms, var=0):
    """One run of N samples with score 2 (an alarm at LIMIT 1) on `alarms`, else 0. `var` may map sample -> variable."""
    s = np.arange(1, N + 1)
    out = pd.DataFrame({"faultNumber": fault, "simulationRun": run, "sample": s,
                        "score": np.where(np.isin(s, list(alarms)), 2.0, 0.0)})
    out["var"] = [var.get(k, 0) for k in s] if isinstance(var, dict) else var
    return out


def test_the_variable_is_read_at_the_start_of_the_first_three_in_a_row_not_at_the_first_crossing():
    frame = pd.concat([
        _scored(1, 1, {3, 4, 5, 6, 8, 9, 10}, var={3: 7, 6: 1, 8: 2, 9: 0, 10: 0}),  # 3-5 is before onset, 6 is a lone crossing
        _scored(1, 2, {6, 8, 9}, var={6: 1, 8: 2}),                                   # no 3 in a row
        _scored(1, 3, {7, 8, 9}, var={7: 4, 8: 2}),
    ])
    got = threshold.detection_start_variable(frame, LIMIT, ONSET)
    assert got.loc[(1, 1)] == 2 and got.loc[(1, 3)] == 4
    assert np.isnan(got.loc[(1, 2)])


def _comparison_frames():
    """PCA and threshold alarms for 7 runs of fault 1 and 1 run of fault 2 (see the expected numbers below)."""
    pca_alarms = {1: {3, 6, 8, 9, 10, 11, 12}, 2: {8, 9, 10}, 3: set(), 4: {7, 8, 9}, 5: {7, 8, 9}, 6: set(),
                  7: {10, 11, 12}}
    thr_alarms = {1: set(), 2: {9}, 3: {7, 8, 9}, 4: {7, 8, 9}, 5: {2, 10, 11, 12}, 6: set(), 7: {7, 8, 9}}
    pca = [_scored(1, r, a) for r, a in pca_alarms.items()] + [_scored(2, 1, {6, 7, 8})]
    thr = [_scored(1, r, a) for r, a in thr_alarms.items()] + [_scored(2, 1, set())]
    return pd.concat(pca, ignore_index=True), pd.concat(thr, ignore_index=True)


def test_hidden_alarm_shares_by_hand():
    pca, thr = _comparison_frames()
    got = threshold.hidden_alarm_shares(pca, thr, LIMIT, LIMIT, ONSET)
    # fault 1: PCA alarm samples after onset = 6+3+0+3+3+0+3 = 18, of which the threshold is silent on 6+2+0+0+3+0+3 = 14
    assert got.loc[1, "n_pca_alarm_samples"] == 18
    assert got.loc[1, "hidden_samples_share"] == pytest.approx(14 / 18)
    # PCA detects runs 1, 2, 4, 5, 7; the threshold stays silent up to that sample in runs 1 and 5 only
    assert got.loc[1, "n_pca_detected_runs"] == 5
    assert got.loc[1, "hidden_runs_share"] == pytest.approx(2 / 5)
    assert got.loc[2, "hidden_samples_share"] == 1.0 and got.loc[2, "hidden_runs_share"] == 1.0


def test_paired_timing_by_hand():
    pca, thr = _comparison_frames()
    got = threshold.paired_timing(pca, thr, LIMIT, LIMIT, ONSET)
    # fault 1 runs: 1,2 PCA only; 3 threshold only; 4 same; 5 PCA earlier (9 vs 12); 6 neither; 7 PCA later (12 vs 9)
    expected = {"pca_earlier": 3 / 7, "pca_later": 2 / 7, "same": 1 / 7, "neither": 1 / 7,
                "pca_only": 2 / 7, "thr_only": 1 / 7}
    for column, share in expected.items():
        assert got.loc[1, column] == pytest.approx(share), column
    assert got.loc[2, "pca_earlier"] == 1.0
    np.testing.assert_allclose(got[["pca_earlier", "pca_later", "same", "neither"]].sum(axis=1), 1.0)


def test_the_comparison_refuses_frames_that_do_not_line_up():
    pca, thr = _comparison_frames()
    with pytest.raises(ValueError, match="same runs and samples"):
        threshold.paired_timing(pca, thr.iloc[:-1], LIMIT, LIMIT, ONSET)


def test_limit_run_samples_up_to_skip_do_not_set_the_limit():
    rng = np.random.default_rng(3)
    variables = [f"v{i}" for i in range(6)]

    def fake_load(name, runs, **kwargs):
        if list(runs) == [1, 2, 3, 4]:
            return _normal_runs(rng, 4)
        frame = _normal_runs(rng, 2, first_run=10)
        frame.loc[frame["sample"] <= 10, variables] = 1000.0  # start-up rows far outside any limit
        return frame

    split = {"groups": {"fit": [1, 2, 3, 4], "limit": [10, 11]}}
    _, with_skip = threshold.fit_on_training(split, load=fake_load, variables=variables, skip=10)
    _, no_skip = threshold.fit_on_training(split, load=fake_load, variables=variables)
    assert with_skip["thr-max"]["1%"] < 10 < no_skip["thr-max"]["1%"]
