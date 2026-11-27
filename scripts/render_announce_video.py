"""Render the announcement animation (real SPE traces, results/animation/announce_traces.json) to a silent looping GIF
and an H.264 MP4, plus one still PNG per scene.

Writes results/animation/announce.gif, announce.mp4 and stills/scene_<n>.png (overwritten on rerun). The MP4 needs
ffmpeg on PATH; without it the GIF and stills are still written.
Usage: .venv/Scripts/python scripts/render_announce_video.py
"""
import itertools
import shutil
import subprocess
import sys
import time

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import announce_video as av, prepare  # noqa: E402

STILL_FRAMES = {1: 20, 2: 120, 3: 220, 4: 250, 5: 300}  # one representative frame per scene
GIF_MAX_MB = 8
BRAND = [av.BG, av.PANEL, av.BORDER, av.TEXT, av.MUTED, av.LINE, av.ALARM, av.NORMAL]


def _rgb(hex_colour):
    return tuple(int(hex_colour[i:i + 2], 16) for i in (1, 3, 5))


def brand_colours(steps=8):
    """The 8 brand colours plus the blends between every pair (what anti-aliased edges produce), as RGB tuples."""
    colours = [_rgb(c) for c in BRAND]
    for (a, b) in itertools.combinations(colours, 2):
        colours += [tuple(round(a[i] + (b[i] - a[i]) * k / steps) for i in range(3)) for k in range(1, steps)]
    colours = list(dict.fromkeys(colours))
    assert len(colours) <= 256
    return colours


def to_palette_image(img, colours):
    """Nearest-colour mapping of an RGB image onto `colours`, exact (Pillow's own mapping is only approximate)."""
    arr = np.asarray(img)
    packed = (arr[..., 0].astype(np.int32) << 16) | (arr[..., 1].astype(np.int32) << 8) | arr[..., 2]
    uniq, inverse = np.unique(packed, return_inverse=True)
    uniq_rgb = np.stack([uniq >> 16, (uniq >> 8) & 255, uniq & 255], axis=1)
    pal = np.array(colours, dtype=np.int32)
    nearest = ((uniq_rgb[:, None, :] - pal[None, :, :]) ** 2).sum(axis=2).argmin(axis=1)
    out = Image.fromarray(nearest[inverse.reshape(packed.shape)].astype(np.uint8), mode="P")
    out.putpalette([v for c in colours for v in c] + [0] * 3 * (256 - len(colours)))
    return out


def write_gif(path, frames):
    """frames: list of RGB images in play order. Consecutive identical frames are merged into one longer frame."""
    colours = brand_colours()
    runs = []  # [image, number of frames]
    for img in frames:
        if runs and runs[-1][0] is img:
            runs[-1][1] += 1
        else:
            runs.append([img, 1])
    quant = {}
    seq = []
    for img, n in runs:
        if id(img) not in quant:
            quant[id(img)] = to_palette_image(img, colours)
        seq.append((quant[id(img)], n * 1000 // av.FPS))
    seq[0][0].save(path, save_all=True, append_images=[q for q, _ in seq[1:]], duration=[d for _, d in seq], loop=0,
                   optimize=False)


def write_mp4(path, frames, ffmpeg):
    """H.264, yuv420p, BT.709, no audio, faststart; frames are piped to ffmpeg as raw RGB."""
    w, h = av.FRAME_SIZE
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", str(av.FPS), "-i", "-", "-an", "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
           "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-profile:v", "high", "-colorspace", "bt709",
           "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for img in frames:
        proc.stdin.write(img.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")


def main():
    t0 = time.perf_counter()
    traces = av.load_traces()
    fonts = av.load_fonts()
    states = list(av.frame_states(traces))
    cache = {}  # equal states look equal: draw each once
    frames = []
    for s in states:
        if s not in cache:
            cache[s] = av.render_frame(s, fonts)
        frames.append(cache[s])
    print(f"font: {fonts.name}; {len(frames)} frames, {len(cache)} distinct drawn")

    (av.ANIM_DIR / "stills").mkdir(parents=True, exist_ok=True)
    for scene, t in STILL_FRAMES.items():
        assert av.scene_of(t) == scene
        frames[t].save(av.ANIM_DIR / "stills" / f"scene_{scene}.png")

    gif = av.ANIM_DIR / "announce.gif"
    write_gif(gif, frames)
    size_mb = gif.stat().st_size / 1e6
    print(f"{gif.name}: {size_mb:.2f} MB" + ("" if size_mb < GIF_MAX_MB else f"  OVER {GIF_MAX_MB} MB"))

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print("ffmpeg not found: MP4 not written")
    else:
        mp4 = av.ANIM_DIR / "announce.mp4"
        write_mp4(mp4, frames, ffmpeg)
        print(f"{mp4.name}: {mp4.stat().st_size / 1e6:.2f} MB (ffmpeg: {ffmpeg})")
    print(prepare.runtime_line(t0))


if __name__ == "__main__":
    main()
