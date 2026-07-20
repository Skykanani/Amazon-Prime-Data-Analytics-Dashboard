"""Key detection over time, with modulation timestamps.

A single global key estimate is wrong for a large fraction of Hindi film songs
(final-chorus key lifts are routine), so we score keys in a sliding window and
report every sustained change.

Caveat baked into the output: Krumhansl-style profiles are major/minor. A
raga-derived mode gets mapped to its nearest Western key (usually the relative
major/minor of its pitch set), which is the right frame for a guitarist with a
capo, but the "mode" field is a guess, not gospel.
"""

from __future__ import annotations

import numpy as np

from .chords import PITCHES

# Krumhansl-Kessler profiles.
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
MAJ = (MAJ - MAJ.mean()) / MAJ.std()
MIN = (MIN - MIN.mean()) / MIN.std()

# Major-scale membership mask, rotated per tonic.
_MAJOR_SET = np.zeros(12)
_MAJOR_SET[[0, 2, 4, 5, 7, 9, 11]] = 1.0



def detect_keys(chroma_sync: np.ndarray, beat_times: np.ndarray,
                duration: float, window_seconds: float = 16.0) -> list[dict]:
    """Two-stage: (1) track the diatonic PITCH SET (key signature) over time —
    that is what actually changes at a modulation — then (2) pick tonic/mode
    within each stable span.

    Tonic-first tracking failed measurably: relative keys share a pitch set, so
    a Dm-Bb-F-C verse flickers between D min and F maj, and a plain A-major
    chord inside D major (all three notes diatonic) got promoted to a fake
    modulation. Set-membership scoring is immune to both.
    """
    n = chroma_sync.shape[1]
    if n < 4:
        return []
    frame_dur = duration / max(n, 1)
    win = int(np.clip(window_seconds / frame_dur, 8, n))
    half = win // 2

    set_scores = np.zeros((12, n))
    for t in range(n):
        lo, hi = max(0, t - half), min(n, t + half + 1)
        v = chroma_sync[:, lo:hi].mean(1)
        v = v / (v.sum() + 1e-9)
        for k in range(12):
            mask = np.roll(_MAJOR_SET, k)
            set_scores[k, t] = float((v * mask).sum() - (v * (1 - mask)).sum())
    # Sticky tracking, not per-frame argmax: neighbouring key signatures
    # differ by ONE pitch class (e.g. C vs C#), and until that note sounds the
    # scores tie and noise flips the winner. The incumbent keeps the key
    # unless a challenger beats it by a real margin.
    best = np.zeros(n, dtype=int)
    cur = int(set_scores[:, : min(n, win)].mean(1).argmax())
    for t in range(n):
        cand = int(set_scores[:, t].argmax())
        if set_scores[cand, t] - set_scores[cur, t] > 0.04:
            cur = cand
        best[t] = cur
    from scipy.ndimage import median_filter
    best = median_filter(best, size=min(15, max(3, n // 8) | 1))

    times = np.concatenate([[0.0], beat_times, [duration]])
    spans: list[list] = []  # [set_root, i, j]
    i = 0
    while i < n:
        j = i
        while j + 1 < n and best[j + 1] == best[i]:
            j += 1
        spans.append([int(best[i]), i, j])
        i = j + 1

    def _sec(s):
        return times[min(s[2] + 1, len(times) - 1)] - times[s[1]]

    def _coalesce(sp):
        out = []
        for s in sp:
            if out and out[-1][0] == s[0]:
                out[-1][2] = s[2]
            else:
                out.append(s)
        return out

    # A key a guitarist should re-capo for has to hold for a while; a shorter
    # span is a long chord, a passing tonicisation, or the window straddling a
    # modulation (which shows up as a brief "in between" key signature, e.g.
    # F->C->G). Merge each short span into whichever NEIGHBOUR's key actually
    # scores higher over that stretch — always-backward merging measurably
    # swallowed real final-chorus modulations.
    spans = _coalesce(spans)
    while len(spans) > 1:
        short = min((s for s in spans if _sec(s) < 12.0), key=_sec, default=None)
        if short is None:
            break
        idx = spans.index(short)
        lo, hi = short[1], short[2] + 1
        left = spans[idx - 1][0] if idx > 0 else None
        right = spans[idx + 1][0] if idx + 1 < len(spans) else None
        l_sc = set_scores[left, lo:hi].mean() if left is not None else -np.inf
        r_sc = set_scores[right, lo:hi].mean() if right is not None else -np.inf
        if l_sc >= r_sc:
            spans[idx - 1][2] = short[2]
        else:
            spans[idx + 1][1] = short[1]
        spans.pop(idx)
        spans = _coalesce(spans)
    merged_spans = spans

    out = []
    for set_root, i, j in merged_spans:
        v = chroma_sync[:, i:j + 1].mean(1)
        v = (v - v.mean()) / (v.std() + 1e-9)
        maj_s = float(np.roll(v, -set_root) @ MAJ)
        rel_minor = (set_root + 9) % 12
        min_s = float(np.roll(v, -rel_minor) @ MIN)
        if maj_s >= min_s:
            tonic, mode, rel = set_root, "major", PITCHES[rel_minor] + " minor"
        else:
            tonic, mode, rel = rel_minor, "minor", PITCHES[set_root] + " major"
        out.append({
            "key": PITCHES[tonic] + f" {mode}",
            "relative": rel,
            "tonic": tonic,
            "mode": mode,
            "start": round(float(times[i]), 2),
            "end": round(float(times[min(j + 1, len(times) - 1)]), 2),
            "strength": round(float(set_scores[set_root, i:j + 1].mean()), 3),
        })
    return out
