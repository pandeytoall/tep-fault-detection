"""Tests for src/announce.py: seed-42 run draw, run checks and the trace record (synthetic runs, no data files).

Samples are 1-based; onset 160 as in the testing files; limit 10.0.
"""
import numpy as np
import pandas as pd

from src import announce

LIMIT, ONSET, N = 10.0, 160, 960


def _run(fault, hot_samples=()):
    """One run: SPE 1.0 everywhere, 20.0 (above the limit) at the 1-based `hot_samples`."""
    spe = np.ones(N)
    for s in hot_samples:
        spe[s - 1] = 20.0
    return pd.DataFrame({"faultNumber": fault, "simulationRun": 7, "sample": np.arange(1, N + 1), "spe": spe})


def test_draw_order_is_the_seed_42_permutation_of_all_run_ids():
    order = announce.draw_order()
    assert sorted(order) == list(range(1, 501))
    assert order == announce.draw_order()
    assert order[:5] == [int(r) for r in np.random.default_rng(42).permutation(np.arange(1, 501))[:5]]


def test_fault1_delay_is_minutes_from_onset_to_the_third_alarm_of_a_three_in_a_row():
    frame = _run(1, hot_samples=[163, 164, 165])  # third alarm at sample 165 -> (165 - 160) * 3
    result = announce.score_run(frame, LIMIT, ONSET)
    assert result["delay_min"] == 15.0
    assert result["sustained_alarm_sample"] == 165
    assert result["exceed_count_post_onset"] == 3


def test_isolated_alarms_are_not_a_sustained_alarm():
    frame = _run(3, hot_samples=[170, 172, 174, 300, 301])
    result = announce.score_run(frame, LIMIT, ONSET)
    assert result["delay_min"] is None and result["sustained_alarm_sample"] is None
    assert result["exceed_count_post_onset"] == 5


def test_alarms_before_onset_do_not_count_toward_a_sustained_alarm():
    frame = _run(3, hot_samples=[100, 101, 102, 160, 161])
    result = announce.score_run(frame, LIMIT, ONSET)
    assert result["sustained_alarm_sample"] is None  # 160 is not after onset, so 161 is a lone post-onset alarm
    assert result["exceed_count_post_onset"] == 1


def test_fault1_accepted_only_on_the_target_delay():
    assert announce.fault1_rejection(dict(delay_min=15.0), target_min=15.0) is None
    assert "12.0" in announce.fault1_rejection(dict(delay_min=12.0), target_min=15.0)
    assert announce.fault1_rejection(dict(delay_min=None), target_min=15.0) is not None


def test_fault3_accepted_with_no_sustained_alarm_and_count_in_window():
    ok = dict(sustained_alarm_sample=None, exceed_count_post_onset=8)
    assert announce.fault3_rejection(ok, n_post=800, window=(0.005, 0.02)) is None
    assert announce.fault3_rejection(dict(ok, sustained_alarm_sample=400), 800, (0.005, 0.02)) is not None
    assert announce.fault3_rejection(dict(ok, exceed_count_post_onset=3), 800, (0.005, 0.02)) is not None  # < 4
    assert announce.fault3_rejection(dict(ok, exceed_count_post_onset=17), 800, (0.005, 0.02)) is not None  # > 16


def test_trace_record_has_the_fields_the_animation_needs():
    frame = _run(1, hot_samples=[163, 164, 165])
    rec = announce.trace_record(frame, run_id=7, limit=LIMIT, onset=ONSET)
    assert rec["run_id"] == 7 and rec["onset_index"] == 160 and rec["sample_interval_min"] == 3
    assert len(rec["spe"]) == N and len(rec["exceed"]) == N and rec["limit"] == LIMIT
    assert rec["exceed"][164] is True and rec["exceed"][0] is False
    assert rec["sustained_alarm_index"] == 164 and rec["delay_min"] == 15.0
    assert rec["window"] == {"first_sample": 1, "last_sample": N}
