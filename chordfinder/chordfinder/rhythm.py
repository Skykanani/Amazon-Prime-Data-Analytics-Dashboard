"""Tempo, beats, and a (deliberately humble) time-signature estimate.

Beat tracking runs on the percussive component only — tabla transients are the
useful signal here, but sustained harmonium/strings confuse the onset envelope,
so we split first.

Time signature: we test beat-group periods 3 and 4 by autocorrelating the
beat-synchronous accent pattern. Keherwa (8-beat) shows up as 4, dadra (6) as 3.
This is the least trustworthy component in the pipeline and its confidence is
reported so the UI can say so.
"""

from __future__ import annotations

import librosa
import numpy as np


def analyze_rhythm(y_perc: np.ndarray, sr: int) -> dict:
    onset_env = librosa.onset.onset_strength(y=y_perc, sr=sr)
    tempo, beats = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr,
                                           trim=False)
    tempo = float(np.atleast_1d(tempo)[0])
    beat_times = librosa.frames_to_time(beats, sr=sr)

    meter, meter_conf, downbeat_phase = _estimate_meter(onset_env, beats)
    return {
        "tempo_bpm": round(tempo, 1),
        "beats": beat_times.tolist(),
        "beat_frames": beats,
        "meter": meter,
        "meter_confidence": round(meter_conf, 2),
        "downbeat_phase": downbeat_phase,
        "onset_env": onset_env,
    }


def _estimate_meter(onset_env: np.ndarray, beats: np.ndarray):
    if len(beats) < 12:
        return 4, 0.0, 0
    # Accent strength at each beat.
    acc = librosa.util.sync(onset_env[None, :], beats, aggregate=np.max)[0]
    acc = (acc - acc.mean()) / (acc.std() + 1e-9)
    scores = {}
    phases = {}
    for period in (3, 4):
        best = -np.inf
        best_phase = 0
        for phase in range(period):
            marked = acc[phase::period]
            others = np.delete(acc, np.arange(phase, len(acc), period))
            s = marked.mean() - others.mean()
            if s > best:
                best, best_phase = s, phase
        scores[period] = best
        phases[period] = best_phase
    meter = max(scores, key=scores.get)
    top, other = scores[meter], min(scores.values())
    conf = float(np.clip((top - other) / (abs(top) + abs(other) + 1e-9), 0, 1))
    return meter, conf, int(phases[meter])


def bar_starts(beat_times: list[float], meter: int, phase: int) -> list[float]:
    return [beat_times[i] for i in range(phase, len(beat_times), meter)]
