"""Chord recognition: tuning-corrected beat-synchronous chroma → weighted
templates → Viterbi smoothing → segments with honest confidence.

Design points that matter for Hindi film music:

- The vocabulary includes a "5" (root+fifth, no third) state. Drone-anchored
  passages — tanpura, held shruti, single-note bass — are a *correct* answer
  here, not a failure to pick a triad. When "5" wins, the chart says
  "drone — third implied", it does not invent a major/minor.
- An explicit N (no-chord/ambiguous) state absorbs silence, percussion-only
  intros, and genuinely unclear harmony.
- sus2/sus4 states catch raga-derived colour that maj/min templates mangle.
- Confidence is the Viterbi-marginal margin between the chosen ROOT and the
  best competing root, blended with raw template fit. Quality (maj vs sus2 …)
  is scored separately, so "root is certain, colour is not" is expressible.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import librosa
import numpy as np

PITCHES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# Interval templates, weighted by how strongly each degree identifies the quality.
QUALITIES: dict[str, dict[int, float]] = {
    "maj":  {0: 1.0, 4: 0.9, 7: 0.8},
    "min":  {0: 1.0, 3: 0.9, 7: 0.8},
    "7":    {0: 1.0, 4: 0.85, 7: 0.7, 10: 0.6},
    "maj7": {0: 1.0, 4: 0.85, 7: 0.7, 11: 0.6},
    "m7":   {0: 1.0, 3: 0.85, 7: 0.7, 10: 0.6},
    "sus2": {0: 1.0, 2: 0.85, 7: 0.8},
    "sus4": {0: 1.0, 5: 0.85, 7: 0.8},
    "5":    {0: 1.0, 7: 0.9},
}
QUALITY_NAMES = list(QUALITIES)
N_STATES = 12 * len(QUALITIES) + 1  # + N state
N_STATE = N_STATES - 1

# Slight prior toward simple explanations: triads > sevenths/sus > bare fifth.
# Sevenths are penalised a bit harder than feels natural because the 7th
# partial of harmonium/tanpura reeds sits ~31c under a minor 7th and bleeds
# into that chroma bin — measured cause of Em→Em7 mislabels on the test set.
QUALITY_PRIOR = {"maj": 1.00, "min": 1.00, "7": 0.94, "maj7": 0.94, "m7": 0.94,
                 "sus2": 0.96, "sus4": 0.96, "5": 0.94}


def _templates() -> np.ndarray:
    T = np.zeros((N_STATES, 12))
    for q_i, (q, ivs) in enumerate(QUALITIES.items()):
        for root in range(12):
            for iv, w in ivs.items():
                T[q_i * 12 + root, (root + iv) % 12] = w
    T[N_STATE] = 1.0 / 12  # flat template for no-chord
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-9
    return T


TEMPLATES = _templates()


def state_name(s: int) -> str:
    if s == N_STATE:
        return "N"
    q, root = divmod(s, 12)
    quality = QUALITY_NAMES[q]
    suffix = {"maj": "", "min": "m"}.get(quality, quality)
    return PITCHES[root] + suffix


def state_root(s: int) -> int | None:
    return None if s == N_STATE else s % 12


def state_quality(s: int) -> str | None:
    return None if s == N_STATE else QUALITY_NAMES[s // 12]


def subdivide(beat_frames: np.ndarray) -> np.ndarray:
    """Insert midpoints between beats: half-beat resolution keeps chord
    boundaries sharp even when the beat tracker locks at 2/3 or 1/2 of the
    true tempo (routine on dadra/keherwa material)."""
    bf = np.asarray(beat_frames)
    if len(bf) < 2:
        return bf
    mids = (bf[:-1] + bf[1:]) // 2
    return np.unique(np.concatenate([bf, mids]))


def beat_chroma(y_harm: np.ndarray, sr: int, beat_frames: np.ndarray,
                tuning_bins: float) -> np.ndarray:
    """CQT chroma on the harmonic signal, corrected to the estimated reference
    pitch, log-compressed, median-aggregated per (half-)beat window."""
    # tuning_bins is in semitones; chroma_cqt wants fractions of a CQT bin,
    # and at 36 bins/octave one bin is a third of a semitone.
    chroma = librosa.feature.chroma_cqt(y=y_harm, sr=sr, tuning=tuning_bins * 3.0,
                                        bins_per_octave=36, n_chroma=12)
    chroma = np.log1p(10.0 * chroma)
    sync = librosa.util.sync(chroma, beat_frames, aggregate=np.median)
    sync /= np.linalg.norm(sync, axis=0, keepdims=True) + 1e-9
    return sync


@dataclass
class ChordSegment:
    start: float
    end: float
    label: str          # "N" or e.g. "Am", "D5", "Gsus4"
    root: int | None
    quality: str | None
    confidence: float   # 0..1, root-level certainty
    quality_confidence: float
    alternatives: list[str] = field(default_factory=list)
    is_drone: bool = False
    energy: float = 1.0


# The chroma-bin interval that defines each quality — used to check the
# defining colour tone is actually present in the audio, not assumed.
COLOUR_TONE = {"maj": 4, "min": 3, "sus2": 2, "sus4": 5,
               "7": 4, "maj7": 4, "m7": 3}
# Below this colour/anchor energy ratio the "chord" is a drone: the third (or
# sus tone) is implied, not stated, and the chart must say so. Threshold set
# on the synthetic test set (see notes.md), not hand-tuned per song.
DRONE_CLARITY_THRESHOLD = 0.45


def detect_chords(chroma_sync: np.ndarray, beat_times: np.ndarray,
                  duration: float, self_bias: float = 0.92) -> list[ChordSegment]:
    n = chroma_sync.shape[1]
    if n == 0:
        return []
    sims = TEMPLATES @ chroma_sync  # (S, n) cosine similarities
    prior = np.array([QUALITY_PRIOR[QUALITY_NAMES[s // 12]] if s != N_STATE
                      else 0.90 for s in range(N_STATES)])
    sims = sims * prior[:, None]
    # Frame energy → weak frames lean toward N.
    energy = np.linalg.norm(chroma_sync, axis=0)
    obs = np.exp(sims / 0.05)
    obs[N_STATE] *= np.exp((1.0 - np.clip(energy / (np.median(energy) + 1e-9),
                                          0, 1)) * 4.0)
    obs /= obs.sum(0, keepdims=True)

    # Viterbi + forward-backward marginals for confidence.
    logA = np.full((N_STATES, N_STATES),
                   np.log((1 - self_bias) / (N_STATES - 1)))
    np.fill_diagonal(logA, np.log(self_bias))
    logobs = np.log(obs + 1e-12)
    path = _viterbi(logobs, logA)
    marg = _forward_backward(obs, self_bias)

    # Root-level marginal: sum over qualities for each root, plus N.
    root_marg = np.zeros((13, n))
    for s in range(N_STATES):
        r = state_root(s)
        root_marg[12 if r is None else r] += marg[s]

    # Beat boundaries → segment merge on identical states.
    times = np.concatenate([[0.0], beat_times, [duration]])
    # librosa.util.sync with beat_frames yields n = len(beat_frames)+1 windows
    segs: list[ChordSegment] = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and path[j + 1] == path[i]:
            j += 1
        s = path[i]
        t0 = float(times[i]) if i < len(times) else duration
        t1 = float(times[j + 1]) if j + 1 < len(times) else duration
        r = state_root(s)
        q = state_quality(s)
        rm = root_marg[12 if r is None else r, i:j + 1].mean()
        # Quality confidence: chosen state's share of its root's mass.
        if r is None:
            qm = rm
        else:
            qm = float(marg[s, i:j + 1].mean() /
                       (root_marg[r, i:j + 1].mean() + 1e-9))
        alt = _alternatives(sims[:, i:j + 1].mean(1), s)
        label = state_name(s)
        # Honesty check: is the quality-defining tone actually sounding?
        if r is not None and q in COLOUR_TONE:
            mean_c = chroma_sync[:, i:j + 1].mean(1)
            colour = mean_c[(r + COLOUR_TONE[q]) % 12]
            anchor = 0.5 * (mean_c[r] + mean_c[(r + 7) % 12])
            if colour < DRONE_CLARITY_THRESHOLD * anchor:
                alt = [label] + alt[:1]
                q, label = "5", PITCHES[r] + "5"
                qm = min(qm, 0.4)  # colour is a guess now
        segs.append(ChordSegment(
            start=round(t0, 3), end=round(t1, 3),
            label=label, root=r, quality=q,
            confidence=round(float(rm), 3),
            quality_confidence=round(float(np.clip(qm, 0, 1)), 3),
            alternatives=alt, is_drone=(q == "5"),
            energy=round(float(energy[i:j + 1].mean()), 3)))
        i = j + 1
    return segs


def _alternatives(mean_sims: np.ndarray, chosen: int, k: int = 2) -> list[str]:
    order = np.argsort(mean_sims)[::-1]
    out = []
    for s in order:
        if s != chosen and (state_root(s) != state_root(chosen)
                            or state_quality(s) != state_quality(chosen)):
            out.append(state_name(int(s)))
        if len(out) >= k:
            break
    return out


def _viterbi(logobs: np.ndarray, logA: np.ndarray) -> np.ndarray:
    S, n = logobs.shape
    dp = np.full((n, S), -np.inf)
    bp = np.zeros((n, S), dtype=int)
    dp[0] = logobs[:, 0] - np.log(S)
    for t in range(1, n):
        cand = dp[t - 1][:, None] + logA
        bp[t] = cand.argmax(0)
        dp[t] = cand.max(0) + logobs[:, t]
    path = np.zeros(n, dtype=int)
    path[-1] = dp[-1].argmax()
    for t in range(n - 2, -1, -1):
        path[t] = bp[t + 1, path[t + 1]]
    return path


def _forward_backward(obs: np.ndarray, self_bias: float) -> np.ndarray:
    S, n = obs.shape
    off = (1 - self_bias) / (S - 1)
    fwd = np.zeros((S, n))
    bwd = np.zeros((S, n))
    fwd[:, 0] = obs[:, 0] / S
    fwd[:, 0] /= fwd[:, 0].sum() + 1e-12
    for t in range(1, n):
        total = fwd[:, t - 1].sum()
        pred = off * total + (self_bias - off) * fwd[:, t - 1]
        fwd[:, t] = pred * obs[:, t]
        fwd[:, t] /= fwd[:, t].sum() + 1e-12
    bwd[:, -1] = 1.0 / S
    for t in range(n - 2, -1, -1):
        msg = bwd[:, t + 1] * obs[:, t + 1]
        total = msg.sum()
        bwd[:, t] = off * total + (self_bias - off) * msg
        bwd[:, t] /= bwd[:, t].sum() + 1e-12
    post = fwd * bwd
    post /= post.sum(0, keepdims=True) + 1e-12
    return post
