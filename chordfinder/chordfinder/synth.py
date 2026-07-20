"""Render audio from a chord chart so the user can A/B it against the record.

Karplus-Strong plucked strings, strummed with slight per-string delay, re-struck
at each bar. This is intentionally guitar-like: if the synthesized strum clashes
with the recording, the chart is wrong at that point — that is the whole test.
"""

from __future__ import annotations

import numpy as np

from .chords import QUALITIES

A4 = 440.0


def _pluck(freq: float, dur: float, sr: int, decay: float = 0.996) -> np.ndarray:
    n = int(dur * sr)
    period = max(2, int(sr / freq))
    buf = np.random.uniform(-1, 1, period)
    out = np.zeros(n)
    for i in range(n):
        out[i] = buf[i % period]
        buf[i % period] = decay * 0.5 * (buf[i % period] + buf[(i + 1) % period])
    env = np.exp(-np.linspace(0, 3.0 / max(dur, 0.5), n))
    return out * env


def _chord_freqs(root: int, quality: str, ref_hz: float) -> list[float]:
    intervals = sorted(QUALITIES.get(quality, {0: 1, 4: 1, 7: 1}))
    freqs = []
    # Voice like a guitar: root in octave 2/3, upper tones above.
    base_midi = 36 + root if root >= 4 else 48 + root
    for k, iv in enumerate(intervals):
        midi = base_midi + iv + (12 if k > 0 and iv < 4 else 0)
        freqs.append(ref_hz * 2 ** ((midi - 69) / 12.0))
        if k == 0:
            freqs.append(ref_hz * 2 ** ((midi + 12 - 69) / 12.0))
    return freqs


def render_chord_track(chart: list[dict], duration: float, sr: int,
                       ref_hz: float = A4, bar_len: float = 2.0) -> np.ndarray:
    out = np.zeros(int(duration * sr) + sr)
    for seg in chart:
        if seg.get("root") is None:
            continue
        t, end = seg["start"], seg["end"]
        while t < end - 0.05:
            strum_dur = min(max(end - t, 0.3), bar_len, 4.0)
            freqs = _chord_freqs(seg["root"], seg["quality"], ref_hz)
            start_i = int(t * sr)
            for si, f in enumerate(freqs):
                sig = _pluck(f, strum_dur, sr) * 0.28
                i0 = start_i + int(si * 0.012 * sr)  # strum spread
                out[i0:i0 + len(sig)] += sig[:len(out) - i0]
            t += bar_len
    peak = np.abs(out).max()
    if peak > 0:
        out = out / peak * 0.85
    return out[:int(duration * sr)]
