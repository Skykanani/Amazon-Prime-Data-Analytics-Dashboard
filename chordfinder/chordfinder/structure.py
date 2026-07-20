"""Song-structure segmentation.

Novelty detection on a beat-synchronous self-similarity matrix gives section
boundaries; agglomerative clustering of section-level features groups repeats.
The intro/mukhda/antara/chorus names are HEURISTIC (position + repetition
count); the UI labels them as guesses. Cluster letters (A, B, C…) are the
trustworthy part — "these sections are the same music" — and that is what lets
the user learn only the unique sections.
"""

from __future__ import annotations

import librosa
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import gaussian_filter1d


def detect_structure(y: np.ndarray, sr: int, chroma_sync: np.ndarray,
                     beat_times: np.ndarray, duration: float) -> list[dict]:
    n = chroma_sync.shape[1]
    if n < 16:
        return [{"start": 0.0, "end": round(duration, 2), "cluster": "A",
                 "guess": "song"}]
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    beat_frames = librosa.time_to_frames(beat_times, sr=sr)
    mfcc_sync = librosa.util.sync(mfcc, beat_frames, aggregate=np.median)
    m = min(n, mfcc_sync.shape[1])
    feat = np.vstack([chroma_sync[:, :m] * 2.0,
                      mfcc_sync[1:, :m] / (np.abs(mfcc_sync[1:, :m]).max() + 1e-9)])

    rec = librosa.segment.recurrence_matrix(feat, width=3, mode="affinity",
                                            sym=True)
    novelty = _checkerboard_novelty(rec, kernel=min(16, m // 4))
    # Peak-pick boundaries, at least 8 beats apart.
    from scipy.signal import find_peaks
    peaks, _ = find_peaks(novelty, distance=8,
                          prominence=float(np.std(novelty)) * 0.5)
    bounds = [0] + [int(p) for p in peaks if 8 <= p <= m - 8] + [m]
    bounds = sorted(set(bounds))

    # Cluster sections by mean feature.
    sec_feats = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        v = feat[:, a:b].mean(1)
        sec_feats.append(v / (np.linalg.norm(v) + 1e-9))
    labels = _cluster(np.array(sec_feats))

    times = np.concatenate([[0.0], beat_times, [duration]])
    sections = []
    for (a, b), lab in zip(zip(bounds[:-1], bounds[1:]), labels):
        sections.append({
            "start": round(float(times[min(a, len(times) - 1)]), 2),
            "end": round(float(times[min(b, len(times) - 1)]), 2),
            "cluster": chr(ord("A") + lab),
        })
    _guess_names(sections, duration)
    return sections


def _checkerboard_novelty(rec: np.ndarray, kernel: int) -> np.ndarray:
    m = rec.shape[0]
    k = max(4, kernel)
    g = np.outer(np.sign(np.arange(-k, k)), np.sign(np.arange(-k, k)))
    taper = np.exp(-0.5 * (np.arange(-k, k) / (k / 2.0)) ** 2)
    g = g * np.outer(taper, taper)
    nov = np.zeros(m)
    for t in range(m):
        lo, hi = t - k, t + k
        if lo < 0 or hi > m:
            continue
        nov[t] = float((rec[lo:hi, lo:hi] * g).sum())
    return gaussian_filter1d(np.maximum(nov, 0), 2)


def _cluster(sec_feats: np.ndarray) -> list[int]:
    if len(sec_feats) == 1:
        return [0]
    Z = linkage(sec_feats, method="average", metric="cosine")
    raw = fcluster(Z, t=0.18, criterion="distance")
    # Relabel in order of first appearance.
    remap, out = {}, []
    for r in raw:
        if r not in remap:
            remap[r] = len(remap)
        out.append(remap[r])
    return out


def _guess_names(sections: list[dict], duration: float) -> None:
    from collections import Counter
    counts = Counter(s["cluster"] for s in sections)
    most_common = counts.most_common(1)[0][0] if counts else "A"
    seen = set()
    for i, s in enumerate(sections):
        c = s["cluster"]
        if i == 0 and counts[c] == 1:
            s["guess"] = "intro"
        elif c == most_common and counts[most_common] > 1:
            s["guess"] = "mukhda/chorus"
        elif counts[c] > 1:
            s["guess"] = "antara" if c in seen or True else "antara"
        else:
            s["guess"] = "bridge/interlude"
        seen.add(c)
    if sections and sections[-1]["cluster"] not in {s["cluster"] for s in sections[:-1]} \
            and len(sections) > 2:
        sections[-1]["guess"] = "outro"
