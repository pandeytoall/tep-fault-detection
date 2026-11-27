"""Announcement animation: frame state (what is on screen at frame t) and drawing of one frame.

Copies the approved canvas board (540 x 675 board units, 10 frames per second, 320 frames) and renders it at 2x
(1080 x 1350 px). `frame_state` mirrors the board's renderVals; `render_frame` draws a state with Pillow, 2x
supersampled for smooth edges. Both are pure: the same input always gives the same output.
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ANIM_DIR = ROOT / "results" / "animation"
TRACES_JSON = ANIM_DIR / "announce_traces.json"
FONT_DIR = ANIM_DIR / "fonts"

FPS = 10
N_FRAMES = 320
BOARD_W, BOARD_H = 540, 675
SCALE = 2  # output px per board unit
SUPERSAMPLE = 2  # draw at SCALE * SUPERSAMPLE, then shrink
FRAME_SIZE = (BOARD_W * SCALE, BOARD_H * SCALE)

WIN_START, WIN_END = 100, 300  # 0-based indexes into the run: the 200 samples shown
CAP = 40.0  # SPE is clipped here
DRAW_FRAMES = 55  # frames the line takes to draw
FAULT1_START, FAULT3_START = 45, 135
SCENE_STARTS = (0, 40, 130, 230, 275)  # first frame of scenes 1-5
MAX_DOTS_FAULT1 = 40
CHART_TITLE_LINES = 2  # title lines reserved above the chart panel

BG, PANEL, BORDER = "#D9DCDF", "#E9EBED", "#A7ADB4"
TEXT, MUTED, LINE = "#1F2328", "#4A5058", "#3D4651"
ALARM, NORMAL = "#E08A00", "#C9CDD2"
TITLE = "PLANT ALARM MONITOR"
FOOTER = "Rahul Pandey"

SVG_W, SVG_H = 440, 220  # chart area in board units


@dataclass(frozen=True)
class Traces:
    f1: tuple  # window of the fault 1 SPE, clipped at CAP
    f3: tuple
    limit: float
    onset: int  # window index of the onset line
    alarm1: int  # window index of the fault 1 sustained alarm


def load_traces(path=TRACES_JSON):
    faults = json.loads(Path(path).read_text())["faults"]
    window = {k: tuple(min(float(v), CAP) for v in faults[k]["spe"][WIN_START:WIN_END]) for k in ("1", "3")}
    return Traces(window["1"], window["3"], float(faults["1"]["limit"]), faults["1"]["onset_index"] - WIN_START,
                  faults["1"]["sustained_alarm_index"] - WIN_START)


@dataclass(frozen=True)
class FrameState:
    scene: int
    big_text: str = ""
    big_sub: str = ""
    chart_text: str = ""
    chart_label: str = ""
    chart_note: str = ""
    clock: str = ""
    badge: str = ""
    badge_bg: str = ""
    pts: tuple = ()  # chart points in board units, (x, y)
    dots: tuple = ()  # (x, y, radius)
    limit_y: int = 0
    onset_x: int = 0
    title: str = TITLE
    footer: str = FOOTER

    @property
    def is_chart(self):
        return self.scene in (2, 3)


def all_text(state):
    """Every string a state puts on screen."""
    return [state.title, state.clock, state.big_text, state.big_sub, state.chart_text, state.chart_label,
            state.badge, state.chart_note, "fault starts here ↑", "- - - alarm line", state.footer]


def scene_of(t):
    return sum(t >= s for s in SCENE_STARTS)


def _round(x):
    return math.floor(x + 0.5)  # JavaScript Math.round, as in the board


def _sx(i, n):
    return _round(i / (n - 1) * SVG_W)


def _sy(v):
    return _round(SVG_H - 4 - v / CAP * (SVG_H - 8))


def _draw_line(values, t, start, limit, fault):
    """Points and dots of a trace drawn progressively: the board's `draw`."""
    n = len(values)
    k = max(0, min(n, math.floor((t - start) / DRAW_FRAMES * n)))
    pts = tuple((_sx(i, n), _sy(values[i])) for i in range(k))
    radius = 4 if fault == 1 else 3
    dots = tuple((x, y, radius) for (x, y), v in zip(pts, values) if v > limit)
    return pts, (dots[:MAX_DOTS_FAULT1] if fault == 1 else dots)


def frame_state(t, traces):
    """What is on screen at frame t (0-319): the board's renderVals."""
    scene = scene_of(t)
    base = {"scene": scene, "limit_y": _sy(traces.limit), "onset_x": _sx(traces.onset, len(traces.f1))}
    if scene == 1:
        return FrameState(**base, big_text="I tested 5 ways\nto catch faults\nin a chemical plant.",
                          big_sub="Same rule for all of them:\nonly 1 false alarm in 100 normal readings.")
    if scene == 2:
        pts, dots = _draw_line(traces.f1, t, FAULT1_START, traces.limit, 1)
        fired = len(pts) > traces.alarm1
        return FrameState(**base, pts=pts, dots=dots, clock="FAULT 1", chart_label="Fault 1 · caught",
                          chart_text="A fault starts.\nThe alarm goes off in 15 minutes." if fired else "A fault starts.",
                          badge="ALARM" if fired else "NORMAL", badge_bg=ALARM if fired else NORMAL,
                          chart_note="Typical: half of 500 test runs alarm within 15 minutes." if fired else "")
    if scene == 3:
        pts, dots = _draw_line(traces.f3, t, FAULT3_START, traces.limit, 3)
        done = len(pts) >= len(traces.f3)
        return FrameState(**base, pts=pts, dots=dots, clock="FAULT 3", chart_label="Fault 3 · one of the 3 hidden faults",
                          chart_text="Another fault starts.\nThe alarm stays quiet." if done else "Another fault starts.",
                          badge="NORMAL", badge_bg=NORMAL,
                          chart_note="The few dots are the normal 1-in-100 false alarms, nothing more." if done else "")
    if scene == 4:
        return FrameState(**base, big_text="3 of the 20 faults\nstayed hidden.\nAll 5 methods\nmissed them.",
                          big_sub="Fault 3, which you just saw, is one of them.")
    return FrameState(**base, big_text="Here is why ↓", big_sub="Code and full report: link in the comments.")


def frame_states(traces):
    """The 320 frame states, in order. Frame 319 is followed by frame 0 when the video loops."""
    return (frame_state(t, traces) for t in range(N_FRAMES))


# --- drawing -----------------------------------------------------------------------------------------------------

class Fonts:
    """IBM Plex Sans/Mono from `font_dir` if all four TTFs are there, else matplotlib's bundled DejaVu."""

    def __init__(self, font_dir=FONT_DIR):
        font_dir = Path(font_dir)
        plex = {("sans", False): "IBMPlexSans-Regular.ttf", ("sans", True): "IBMPlexSans-Bold.ttf",
                ("mono", False): "IBMPlexMono-Regular.ttf", ("mono", True): "IBMPlexMono-Bold.ttf"}
        if all((font_dir / f).exists() for f in plex.values()):
            self.name, self._paths = "IBM Plex Sans / Mono", {k: font_dir / f for k, f in plex.items()}
        else:
            ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
            dejavu = {("sans", False): "DejaVuSans.ttf", ("sans", True): "DejaVuSans-Bold.ttf",
                      ("mono", False): "DejaVuSansMono.ttf", ("mono", True): "DejaVuSansMono-Bold.ttf"}
            self.name, self._paths = "DejaVu Sans / Sans Mono (fallback)", {k: ttf / f for k, f in dejavu.items()}
        self._cache = {}

    def get(self, family, size, bold=False, px_per_unit=SCALE * SUPERSAMPLE):
        """Font of `size` board units, at `px_per_unit` pixels per unit."""
        key = (family, size, bold, px_per_unit)
        if key not in self._cache:
            self._cache[key] = ImageFont.truetype(str(self._paths[(family, bold)]), size * px_per_unit)
        return self._cache[key]


def load_fonts(font_dir=FONT_DIR):
    return Fonts(font_dir)


class _Canvas:
    """Draws in board units onto a pixel image `px` pixels per unit."""

    def __init__(self, size_units, px, fonts, bg):
        self.px, self.fonts = px, fonts
        self.img = Image.new("RGB", (round(size_units[0] * px), round(size_units[1] * px)), bg)
        self.d = ImageDraw.Draw(self.img)

    def _p(self, v):
        return v * self.px

    def font(self, family, size, bold=False):
        return self.fonts.get(family, size, bold, self.px)

    def metrics(self, family, size, bold=False):
        """(ascent, descent) in board units: the font's own 'normal' line box."""
        asc, desc = self.font(family, size, bold).getmetrics()
        return asc / self.px, desc / self.px

    def line_height(self, family, size, bold=False):
        return sum(self.metrics(family, size, bold))

    def text_width(self, s, family, size, bold=False, spacing=0.0):
        return self.font(family, size, bold).getlength(s) / self.px + spacing * len(s)

    def text(self, x, baseline, s, family, size, fill, bold=False, spacing=0.0, right=False):
        """Text with its baseline at `baseline`; `spacing` is CSS letter-spacing in board units (also after the last letter)."""
        font = self.font(family, size, bold)
        if right:
            x -= self.text_width(s, family, size, bold, spacing)
        if not spacing:
            self.d.text((self._p(x), self._p(baseline)), s, font=font, fill=fill, anchor="ls")
            return
        for ch in s:
            self.d.text((self._p(x), self._p(baseline)), ch, font=font, fill=fill, anchor="ls")
            x += font.getlength(ch) / self.px + spacing

    def rect(self, x0, y0, x1, y1, fill=None, outline=None, width=1, radius=0):
        self.d.rounded_rectangle((self._p(x0), self._p(y0), self._p(x1) - 1, self._p(y1) - 1), radius=self._p(radius),
                                 fill=fill, outline=outline, width=round(self._p(width)))

    def dashed(self, horizontal, pos, end, width, dash, gap, fill):
        """Axis-aligned dashed line from 0 to `end` at `pos`, dashes starting at 0 (SVG stroke-dasharray, butt caps)."""
        a = 0.0
        while a < end:
            b = min(a + dash, end)
            if horizontal:
                self.d.rectangle((self._p(a), self._p(pos - width / 2), self._p(b) - 1, self._p(pos + width / 2) - 1), fill=fill)
            else:
                self.d.rectangle((self._p(pos - width / 2), self._p(a), self._p(pos + width / 2) - 1, self._p(b) - 1), fill=fill)
            a += dash + gap


def _pre_line(s):
    return s.split("\n") if s else []


def _draw_chart_area(state, fonts, px):
    """The 440 x 220 SVG of the board, as its own image so that it clips at its edges like an SVG."""
    c = _Canvas((SVG_W, SVG_H), px, fonts, PANEL)
    c.dashed(True, state.limit_y, SVG_W, 1.5, 6, 5, TEXT)
    c.dashed(False, state.onset_x, SVG_H, 1.0, 2, 4, MUTED)
    if len(state.pts) > 1:
        c.d.line([(c._p(x), c._p(y)) for x, y in state.pts], fill=LINE, width=round(c._p(2)), joint="curve")
    for x, y, r in state.dots:
        c.d.ellipse((c._p(x - r), c._p(y - r), c._p(x + r), c._p(y + r)), fill=ALARM)
    return c.img


def render_frame(state, fonts, scale=SCALE, supersample=SUPERSAMPLE):
    """One frame as an RGB image of FRAME_SIZE."""
    px = scale * supersample
    c = _Canvas((BOARD_W, BOARD_H), px, fonts, BG)
    pad, gap = 36, 18

    # header row
    asc, desc = c.metrics("mono", 12)
    c.text(pad, pad + asc, state.title, "mono", 12, MUTED, spacing=0.08 * 12)
    c.text(BOARD_W - pad, pad + asc, state.clock, "mono", 12, MUTED, spacing=0.08 * 12, right=True)
    body_top = pad + asc + desc + gap

    # footer row: top border, then the name on the left only
    asc, desc = c.metrics("sans", 14)
    footer_top = BOARD_H - pad - (1 + 12 + asc + desc)
    c.rect(pad, footer_top, BOARD_W - pad, footer_top + 1, fill=BORDER)
    c.text(pad, footer_top + 1 + 12 + asc, state.footer, "sans", 14, TEXT, bold=True)
    body_bottom = footer_top - gap

    if not state.is_chart:
        h1_lh = 42 * 1.1
        lines, sub = _pre_line(state.big_text), _pre_line(state.big_sub)
        a16, d16 = c.metrics("sans", 16)
        total = len(lines) * h1_lh + 16 + len(sub) * (a16 + d16)
        y = body_top + (body_bottom - body_top - total) / 2
        a42, d42 = c.metrics("sans", 42, True)
        for ln in lines:
            c.text(pad, y + (h1_lh - a42 - d42) / 2 + a42, ln, "sans", 42, TEXT, bold=True)
            y += h1_lh
        y += 16
        for ln in sub:
            c.text(pad, y + a16, ln, "sans", 16, MUTED)
            y += a16 + d16
    else:
        h2_lh = 30 * 1.15
        a30, d30 = c.metrics("sans", 30, True)
        y = body_top
        for ln in _pre_line(state.chart_text):
            c.text(pad, y + (h2_lh - a30 - d30) / 2 + a30, ln, "sans", 30, TEXT, bold=True)
            y += h2_lh
        y = body_top + CHART_TITLE_LINES * h2_lh + 14  # reserved: the panel does not move when line 2 appears

        # panel
        a12, d12 = c.metrics("mono", 12)
        a13, d13 = c.metrics("mono", 13, True)
        a16, d16 = c.metrics("sans", 16)
        badge_h = 6 + a13 + d13
        legend_h = a12 + d12
        panel_h = 1 + 14 + badge_h + 8 + (SVG_H + d16) + 6 + legend_h + 14 + 1
        c.rect(pad, y, BOARD_W - pad, y + panel_h, fill=PANEL, outline=BORDER, width=1, radius=2)
        inner_l, inner_r = pad + 1 + 14, BOARD_W - pad - 1 - 14
        row_top = y + 1 + 14
        c.text(inner_l, row_top + (badge_h - a12 - d12) / 2 + a12, state.chart_label, "mono", 12, MUTED)
        badge_w = c.text_width(state.badge, "mono", 13, True) + 20
        c.rect(inner_r - badge_w, row_top, inner_r, row_top + badge_h, fill=state.badge_bg, radius=2)
        c.text(inner_r - badge_w + 10, row_top + 3 + a13, state.badge, "mono", 13, TEXT, bold=True)
        svg_top = row_top + badge_h + 8
        c.img.paste(_draw_chart_area(state, fonts, px), (round(c._p(inner_l)), round(c._p(svg_top))))
        legend_top = svg_top + SVG_H + d16 + 6
        c.text(inner_l, legend_top + a12, "fault starts here ↑", "mono", 12, MUTED)
        c.text(inner_r, legend_top + a12, "- - - alarm line", "mono", 12, MUTED, right=True)
        if state.chart_note:
            a14 = c.metrics("sans", 14)[0]
            c.text(pad, y + panel_h + 14 + a14, state.chart_note, "sans", 14, MUTED)

    if supersample == 1:
        return c.img
    return c.img.resize(FRAME_SIZE, Image.Resampling.LANCZOS)
