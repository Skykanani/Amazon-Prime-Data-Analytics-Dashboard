"""Reference-pitch estimation.

Many Bollywood recordings are not at A440 (tape-speed drift, ensembles tuned to
the harmonium at hand). Everything downstream assumes this runs FIRST: the
chroma is computed with the estimated fractional-semitone correction, so chord
roots land on the right pitch classes.

Limitation: this measures the offset within ±50 cents. A recording a full
semitone away from A440 is indistinguishable from "in tune, different key" —
which is fine for our purpose, because the capo/shape output only needs pitch
classes to be right, not absolute note-name truth.
"""

from __future__ import annotations

import librosa
import numpy as np


def estimate_reference(y_harm: np.ndarray, sr: int) -> dict:
    # Tuning offset in [-0.5, 0.5) SEMITONES. bins_per_octave must stay 12 here:
    # librosa returns fractions of a bin, and with 36 bins/octave the range
    # collapses to ±16.7 cents and real-world detunings wrap around (measured:
    # 49-cent errors on the test set before this was fixed).
    offset = float(librosa.estimate_tuning(y=y_harm, sr=sr, bins_per_octave=12,
                                           resolution=0.01))
    ref_hz = 440.0 * (2.0 ** (offset / 12.0))
    # Confidence: how concentrated the pitch deviations are around the estimate.
    pitches, mags = librosa.piptrack(y=y_harm, sr=sr)
    sel = mags > np.median(mags[mags > 0]) if np.any(mags > 0) else mags > 0
    if np.count_nonzero(sel) > 100:
        dev = librosa.hz_to_midi(pitches[sel]) % 1.0
        dev = np.minimum(np.abs(dev - (offset % 1.0)),
                         1.0 - np.abs(dev - (offset % 1.0)))
        conc = float(np.mean(dev < 0.15))
    else:
        conc = 0.0
    return {
        "cents_offset": round(offset * 100.0, 1),
        "reference_hz": round(ref_hz, 2),
        "tuning_bins": offset,
        "confidence": round(conc, 2),
    }
