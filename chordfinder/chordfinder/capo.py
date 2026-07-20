"""Capo optimisation: find the fret that turns the sounding chords into open
shapes, weighted by how long each chord actually rings in the song."""

from __future__ import annotations

from .chords import PITCHES, ChordSegment

# Playability of a SHAPE (what your left hand fingers), 0–10.
OPEN_SHAPES = {
    ("C", "maj"): 10, ("A", "maj"): 10, ("G", "maj"): 10, ("E", "maj"): 10,
    ("D", "maj"): 10,
    ("A", "min"): 10, ("E", "min"): 10, ("D", "min"): 9,
    ("C", "7"): 8, ("A", "7"): 9, ("B", "7"): 7, ("D", "7"): 8, ("E", "7"): 9,
    ("G", "7"): 8,
    ("C", "maj7"): 8, ("A", "maj7"): 7, ("D", "maj7"): 7, ("G", "maj7"): 6,
    ("E", "maj7"): 6, ("F", "maj7"): 7,
    ("A", "m7"): 9, ("E", "m7"): 9, ("D", "m7"): 8,
    ("A", "sus2"): 8, ("D", "sus2"): 8, ("E", "sus2"): 6, ("G", "sus2"): 6,
    ("A", "sus4"): 8, ("D", "sus4"): 8, ("E", "sus4"): 8, ("G", "sus4"): 6,
    ("E", "5"): 9, ("A", "5"): 9, ("D", "5"): 8, ("G", "5"): 7, ("C", "5"): 6,
    ("F", "maj"): 3, ("B", "maj"): 2, ("F#", "maj"): 2, ("C#", "maj"): 2,
    ("G#", "maj"): 2, ("D#", "maj"): 2, ("A#", "maj"): 2,
    ("B", "min"): 4, ("F#", "min"): 3, ("C#", "min"): 3, ("G#", "min"): 2,
    ("D#", "min"): 2, ("A#", "min"): 2, ("F", "min"): 2, ("G", "min"): 3,
    ("C", "min"): 3,
}
BARRE_DEFAULT = 2.5  # anything not listed: assume barre/awkward


def shape_score(root: int, quality: str) -> float:
    return OPEN_SHAPES.get((PITCHES[root], quality), BARRE_DEFAULT)


def best_capo(segments: list[ChordSegment], max_capo: int = 7) -> dict:
    weights: dict[tuple[int, str], float] = {}
    for s in segments:
        if s.root is None:
            continue
        key = (s.root, s.quality)
        weights[key] = weights.get(key, 0.0) + (s.end - s.start) * s.confidence
    if not weights:
        return {"capo": 0, "score": 0.0, "explanation": "no pitched chords found"}
    results = []
    for capo in range(max_capo + 1):
        score = sum(w * shape_score((root - capo) % 12, q)
                    for (root, q), w in weights.items())
        results.append((score, capo))
    total_w = sum(weights.values())
    results.sort(key=lambda x: (-x[0], x[1]))  # ties → lower capo
    best_score, capo = results[0]
    return {
        "capo": capo,
        "score": round(best_score / (total_w * 10.0), 3),  # 1.0 = all-open
        "alternatives": [{"capo": c, "score": round(s / (total_w * 10.0), 3)}
                         for s, c in results[1:3]],
    }


def shape_for(root: int, quality: str, capo: int) -> dict:
    shape_root = (root - capo) % 12
    return {
        "sounding": PITCHES[root] + _suffix(quality),
        "shape": PITCHES[shape_root] + _suffix(quality),
        "open": shape_score(shape_root, quality) >= 6,
    }


def _suffix(quality: str) -> str:
    return {"maj": "", "min": "m"}.get(quality, quality)
