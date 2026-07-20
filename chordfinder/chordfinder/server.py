"""Practice-mode server.

Serves the analysis JSON, the original audio, and a synthesized chord track
rendered from the chart at the song's detected reference pitch — so the A/B
comparison is against what the chart actually claims, at the recording's own
tuning. Corrections are saved to a sidecar JSON and the chord track re-renders,
so the loop is: listen → fix → listen again.
"""

from __future__ import annotations

import json
import os

import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel

from .analyze import analyze_file, song_id
from .audio_io import list_audio_files
from .chords import PITCHES, QUALITIES
from .synth import render_chord_track

STATIC = os.path.join(os.path.dirname(__file__), "..", "static")


class Correction(BaseModel):
    start: float
    end: float
    label: str  # "N", "Am", "D5", "Gsus4", ...


def _load_analysis(out_dir: str, sid: str) -> dict:
    path = os.path.join(out_dir, sid + ".json")
    if not os.path.exists(path):
        raise HTTPException(404, "song not analyzed yet — run analyze first")
    with open(path) as f:
        a = json.load(f)
    corr_path = os.path.join(out_dir, sid + ".corrections.json")
    if os.path.exists(corr_path):
        with open(corr_path) as f:
            a["corrections"] = json.load(f)
        a["chart"] = _apply_corrections(a["chart"], a["corrections"])
    else:
        a["corrections"] = []
    return a


def _parse_label(label: str):
    if label in ("N", ""):
        return None, None
    for pc in sorted(range(12), key=lambda p: -len(PITCHES[p])):
        if label.startswith(PITCHES[pc]):
            q = {"": "maj", "m": "min"}.get(label[len(PITCHES[pc]):],
                                            label[len(PITCHES[pc]):])
            if q in QUALITIES:
                return pc, q
    return None, None


def _apply_corrections(chart: list[dict], corrections: list[dict]) -> list[dict]:
    for corr in corrections:
        root, quality = _parse_label(corr["label"])
        for seg in chart:
            if seg["start"] < corr["end"] and seg["end"] > corr["start"]:
                mid = (seg["start"] + seg["end"]) / 2
                if corr["start"] <= mid < corr["end"]:
                    seg.update(label=corr["label"], root=root, quality=quality,
                               confidence=1.0, quality_confidence=1.0,
                               corrected=True, verify_by_ear=False,
                               is_drone=(quality == "5"))
    return chart


def make_app(folder: str, out_dir: str) -> FastAPI:
    app = FastAPI(title="Bollywood Chord Finder")
    os.makedirs(out_dir, exist_ok=True)
    files = {song_id(p): p for p in list_audio_files(folder)}

    @app.get("/", response_class=HTMLResponse)
    def index():
        with open(os.path.join(STATIC, "index.html")) as f:
            return f.read()

    @app.get("/api/songs")
    def songs():
        out = []
        for sid, path in files.items():
            analyzed = os.path.exists(os.path.join(out_dir, sid + ".json"))
            out.append({"id": sid, "filename": os.path.basename(path),
                        "analyzed": analyzed})
        return out

    @app.post("/api/analyze/{sid}")
    def analyze(sid: str, separate: str = "hpss"):
        if sid not in files:
            raise HTTPException(404)
        res = analyze_file(files[sid], separate=separate)
        from .analyze import _np_safe
        with open(os.path.join(out_dir, sid + ".json"), "w") as f:
            json.dump(res, f, indent=1, default=_np_safe)
        _invalidate_chord_track(sid)
        return {"ok": True}

    @app.get("/api/song/{sid}")
    def song(sid: str):
        return _load_analysis(out_dir, sid)

    @app.get("/audio/{sid}/original")
    def original(sid: str):
        if sid not in files:
            raise HTTPException(404)
        return FileResponse(files[sid])

    @app.get("/audio/{sid}/chords")
    def chords_track(sid: str):
        cache = os.path.join(out_dir, sid + ".chords.wav")
        if not os.path.exists(cache):
            a = _load_analysis(out_dir, sid)
            sr = 22050
            ref = a["reference_pitch"]["reference_hz"]
            bar = a["meter"]["beats_per_bar"] * 60.0 / max(a["tempo_bpm"], 1)
            y = render_chord_track(a["chart"], a["duration"], sr,
                                   ref_hz=ref, bar_len=bar)
            sf.write(cache, y.astype(np.float32), sr)
        return FileResponse(cache, media_type="audio/wav")

    @app.post("/api/corrections/{sid}")
    def save_correction(sid: str, corr: Correction):
        root, quality = _parse_label(corr.label)
        if corr.label != "N" and root is None:
            raise HTTPException(400, f"can't parse chord label '{corr.label}'")
        path = os.path.join(out_dir, sid + ".corrections.json")
        existing = []
        if os.path.exists(path):
            with open(path) as f:
                existing = json.load(f)
        existing = [c for c in existing
                    if not (c["start"] == corr.start and c["end"] == corr.end)]
        existing.append(corr.model_dump())
        with open(path, "w") as f:
            json.dump(existing, f, indent=1)
        _invalidate_chord_track(sid)
        return {"ok": True, "corrections": len(existing)}

    @app.delete("/api/corrections/{sid}")
    def clear_corrections(sid: str):
        for suffix in (".corrections.json",):
            p = os.path.join(out_dir, sid + suffix)
            if os.path.exists(p):
                os.remove(p)
        _invalidate_chord_track(sid)
        return {"ok": True}

    def _invalidate_chord_track(sid: str):
        p = os.path.join(out_dir, sid + ".chords.wav")
        if os.path.exists(p):
            os.remove(p)

    return app
