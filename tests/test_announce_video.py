"""Tests for src/announce_video.py: frame states and scenes of the announcement animation, and one rendered frame.

Real traces (results/animation/announce_traces.json) are the input, as in the video. Expected numbers come from the
spec (window = indexes 100-299, onset at 160, progressive draw over 55 frames from frame 45 / 135) or are computed
independently from the raw JSON with numpy.
"""
import json

import numpy as np
import pytest

from src import announce_video as av

TRACES_JSON = av.TRACES_JSON


@pytest.fixture(scope="module")
def traces():
    return av.load_traces(TRACES_JSON)


@pytest.fixture(scope="module")
def states(traces):
    return list(av.frame_states(traces))


@pytest.fixture(scope="module")
def raw():
    return json.loads(TRACES_JSON.read_text())["faults"]


def test_video_has_320_frames_at_10_fps(states):
    assert len(states) == 320
    assert av.FPS == 10
    assert av.FRAME_SIZE == (1080, 1350)


@pytest.mark.parametrize("t, scene", [(0, 1), (39, 1), (40, 2), (129, 2), (130, 3), (229, 3), (230, 4), (274, 4), (275, 5), (319, 5)])
def test_scene_boundaries(t, scene):
    assert av.scene_of(t) == scene


def test_scene_text_at_the_boundaries(states):
    assert states[39].big_text == "I tested 5 ways\nto catch faults\nin a chemical plant."
    assert states[39].big_sub == "Same rule for all of them:\nonly 1 false alarm in 100 normal readings."
    assert states[40].chart_text == "A fault starts." and states[40].clock == "FAULT 1"
    assert states[129].chart_label == "Fault 1 · caught"
    assert states[130].chart_text == "Another fault starts." and states[130].clock == "FAULT 3"
    assert states[130].chart_label == "Fault 3 · one of the 3 hidden faults"
    assert states[229].chart_text == "Another fault starts.\nThe alarm stays quiet."
    assert states[230].big_text == "3 of the 20 faults\nstayed hidden.\nAll 5 methods\nmissed them."
    assert states[230].big_sub == "Fault 3, which you just saw, is one of them."
    assert states[275].big_text == "Here is why ↓"
    assert states[275].big_sub == "Code and full report: link in the comments."


def test_chart_draws_progressively_over_55_frames_from_frame_45_and_135(states):
    assert len(states[45].pts) == 0 and len(states[46].pts) == 3  # floor(1 / 55 * 200) = 3
    assert len(states[100].pts) == 200  # fully drawn after 55 frames
    assert len(states[135].pts) == 0 and len(states[136].pts) == 3 and len(states[190].pts) == 200


def test_fault1_badge_turns_alarm_only_after_the_sustained_alarm_index(traces, states, raw):
    sustained = raw["1"]["sustained_alarm_index"]  # 164, 0-based index into the full run
    window_alarm = sustained - 100
    assert window_alarm == 64
    for t in range(40, 130):
        s = states[t]
        drawn_last = len(s.pts) - 1  # window index of the newest drawn point
        # ALARM exactly once the sustained-alarm sample itself (index 64, the third alarm) is on screen, never before
        assert (s.badge == "ALARM") == (drawn_last >= window_alarm), t
    # first ALARM frame: floor((63 - 45) / 55 * 200) = 65 points drawn, so the alarm point (index 64) is on screen
    assert states[62].badge == "NORMAL" and states[63].badge == "ALARM"
    assert states[62].chart_text == "A fault starts."
    assert states[63].chart_text == "A fault starts.\nThe alarm goes off in 15 minutes."
    assert states[129].chart_note == "Typical: half of 500 test runs alarm within 15 minutes."
    assert (states[63].badge_bg, states[62].badge_bg) == ("#E08A00", "#C9CDD2")


def test_fault3_badge_never_turns_alarm(states):
    assert {states[t].badge for t in range(130, 230)} == {"NORMAL"}
    assert states[189].chart_note == "" and states[190].chart_note.startswith("The few dots are the normal")


def test_footer_shows_only_the_author_name(states):
    for s in states:
        assert s.footer == "Rahul Pandey"
        assert "simulated" not in " ".join(av.all_text(s)).lower()


def test_fault1_never_shows_more_than_40_dots(states):
    assert max(len(s.dots) for s in states[40:130]) == 40
    assert all(len(s.dots) <= 40 for s in states)


def test_fault3_dots_are_exactly_the_points_above_the_limit(traces, states, raw):
    spe = np.array(raw["3"]["spe"][100:300])
    expected = int((spe > raw["3"]["limit"]).sum())
    assert expected > 0
    assert len(states[190].dots) == expected
    assert len(states[229].dots) == expected


def test_trace_window_is_clipped_at_40_and_onset_line_is_at_sample_160(traces, raw):
    spe = np.array(raw["1"]["spe"][100:300])
    assert len(traces.f1) == 200
    assert max(traces.f1) == 40.0 and spe.max() > 40
    assert traces.f1[0] == pytest.approx(spe[0])
    assert traces.onset == 60  # index 160 is the onset, window starts at index 100


def test_rendered_frame_has_the_target_size_and_no_text_right_of_the_footer_name(states):
    fonts = av.load_fonts()
    img = av.render_frame(states[0], fonts)
    assert img.size == (1080, 1350) and img.mode == "RGB"
    # Footer row sits above the bottom padding (72 px at 2x); below its top border, right half must be plain background.
    x0, x1 = 540, 1080 - 72
    y0, y1 = 1350 - 72 - 40, 1350 - 72
    region = np.asarray(img.crop((x0, y0, x1, y1)))
    assert (region == np.array([0xD9, 0xDC, 0xDF])).all()
    # and the name is there on the left
    left = np.asarray(img.crop((72, y0, 400, y1)))
    assert (left != np.array([0xD9, 0xDC, 0xDF])).any()


def test_chart_panel_top_is_the_same_on_every_frame_of_each_chart_scene(states):
    fonts = av.load_fonts()
    panel = np.array([0xE9, 0xEB, 0xED])
    tops = {2: set(), 3: set()}
    seen = set()
    for s in states:
        if not s.is_chart or s in seen:
            continue
        seen.add(s)
        col = np.asarray(av.render_frame(s, fonts, supersample=1))[:, 700]  # right of nothing but title glyph blends
        tops[s.scene].add(int(np.argmax((col == panel).all(axis=1))))
    assert all(len(v) == 1 for v in tops.values()), tops
    assert tops[2] == tops[3]
    print("panel top y (px):", tops)


def test_every_text_line_fits_inside_the_frame(states):
    fonts = av.load_fonts()
    draw = av.ImageDraw.Draw(av.Image.new("RGB", (1, 1)))
    width = av.BOARD_W - 36  # text starts at the 36-unit left margin and must end inside the frame

    def w(s, family, size, bold):
        return draw.textlength(s, font=fonts.get(family, size, bold, px_per_unit=1))

    for s in states:
        for line in s.big_text.splitlines():
            assert w(line, "sans", 42, True) <= width, line
        for line in s.big_sub.splitlines():
            assert w(line, "sans", 16, False) <= width, line
        for line in s.chart_text.splitlines():
            assert w(line, "sans", 30, True) <= width, line
        assert w(s.chart_label, "mono", 12, False) <= 438 - 80, s.chart_label  # leaves room for the badge
