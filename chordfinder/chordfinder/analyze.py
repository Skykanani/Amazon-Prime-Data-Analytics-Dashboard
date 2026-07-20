"""Pipeline orchestrator: audio file → analysis dict (JSON-serializable)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time

import numpy as np

from . import audio_io, capo, chords, key, rhythm, structure, tuning

CONFIDENCE_VERIFY_THRESHOLD = 0.55  # below this the UI says "verify by ear"


def _np_safe(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"not JSON serializable: {type(o)}")


def song_id(path: str) -> str:
    return hashlib.sha1(os.path.abspath(path).encode()).hexdigest()[:12]


def analyze_file(path: str, separate: str = "hpss") -> dict:
    t0 = time.time()
    y, sr = audio_io.load(path)
    duration = len(y) / sr

    sep_used = "hpss"
    y_harm = y_perc = None
    if separate == "demucs":
        res = audio_io.separate_demucs(path, sr)
        if res is not None:
            y_harm, y_perc = res
            sep_used = "demucs"
    if y_harm is None:
        y_harm, y_perc = audio_io.separate_hpss(y)

    tune = tuning.estimate_reference(y_harm, sr)
    rhy = rhythm.analyze_rhythm(y_perc, sr)
    beat_frames = rhy.pop("beat_frames")
    rhy.pop("onset_env")
    # Half-beat resolution: keeps chord boundaries sharp when the beat
    # tracker locks at 2/3 or 1/2 of the true tempo.
    import librosa as _lr
    sub_frames = chords.subdivide(beat_frames)
    sub_times = _lr.frames_to_time(sub_frames, sr=sr)

    chroma_sync = chords.beat_chroma(y_harm, sr, sub_frames,
                                     tune["tuning_bins"])
    segs = chords.detect_chords(chroma_sync, sub_times, duration)
    keys = key.detect_keys(chroma_sync, sub_times, duration)
    sections = structure.detect_structure(y, sr, chroma_sync, sub_times,
                                          duration)
    capo_info = capo.best_capo(segs)

    chart = []
    for s in segs:
        d = dataclasses.asdict(s)
        if s.root is not None:
            d.update(capo.shape_for(s.root, s.quality, capo_info["capo"]))
        d["verify_by_ear"] = s.confidence < CONFIDENCE_VERIFY_THRESHOLD
        if s.is_drone:
            d["note"] = "drone — third implied, not stated"
        chart.append(d)

    return {
        "id": song_id(path),
        "path": os.path.abspath(path),
        "filename": os.path.basename(path),
        "duration": round(duration, 2),
        "separation": sep_used,
        "reference_pitch": {k: v for k, v in tune.items() if k != "tuning_bins"},
        "tempo_bpm": rhy["tempo_bpm"],
        "meter": {"beats_per_bar": rhy["meter"],
                  "confidence": rhy["meter_confidence"],
                  "caveat": "meter detection is heuristic; keherwa reports as 4"},
        "keys": keys,
        "capo": capo_info,
        "chart": chart,
        "sections": sections,
        "beats": rhy["beats"],
        "analysis_seconds": round(time.time() - t0, 1),
        "verified_against_recording": False,
    }


def analyze_folder(folder: str, out_dir: str, separate: str = "hpss") -> list[dict]:
    os.makedirs(out_dir, exist_ok=True)
    results = []
    for path in audio_io.list_audio_files(folder):
        print(f"analyzing {os.path.basename(path)} ...", flush=True)
        try:
            res = analyze_file(path, separate=separate)
        except Exception as e:  # keep going through the folder
            print(f"  FAILED: {e}")
            continue
        with open(os.path.join(out_dir, res["id"] + ".json"), "w") as f:
            json.dump(res, f, indent=1, default=_np_safe)
        print(f"  done in {res['analysis_seconds']}s — capo {res['capo']['capo']}, "
              f"{len(res['chart'])} chord segments")
        results.append(res)
    return results
