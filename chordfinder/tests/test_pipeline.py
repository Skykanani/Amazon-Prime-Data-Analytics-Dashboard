"""Fast sanity tests: units, naming, capo math, corrections, and one
end-to-end run on a short rendered song with known chords."""

import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from chordfinder import capo, chords, synthgt  # noqa: E402
from chordfinder.evaluate import _parse, ACCEPT  # noqa: E402
from chordfinder.server import _parse_label, _apply_corrections  # noqa: E402


def test_templates_shape_and_norm():
    assert chords.TEMPLATES.shape == (chords.N_STATES, 12)
    norms = np.linalg.norm(chords.TEMPLATES, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)


def test_state_names_round_trip():
    assert chords.state_name(chords.N_STATE) == "N"
    # C maj is state (quality 0='maj', root 0)
    assert chords.state_name(0) == "C"
    for s in range(chords.N_STATES - 1):
        name = chords.state_name(s)
        pc, q = _parse(name)
        assert pc == chords.state_root(s), name
        assert q == chords.state_quality(s), name


def test_capo_prefers_open_shapes():
    # A chart entirely in Eb major (Eb, Cm, Ab, Bb) should NOT stay at capo 0.
    segs = []
    t = 0.0
    for root in (3, 0, 8, 10):
        quality = "min" if root == 0 else "maj"
        segs.append(chords.ChordSegment(start=t, end=t + 4, label="x",
                                        root=root, quality=quality,
                                        confidence=1.0, quality_confidence=1.0))
        t += 4
    res = capo.best_capo(segs)
    assert res["capo"] > 0
    # Both are legitimate: capo 1 (D, Bm, G, A — one barre) or
    # capo 3 (C, Am, F, G — one F). Anything else is wrong.
    assert res["capo"] in (1, 3)


def test_shape_for():
    s = capo.shape_for(3, "maj", 3)  # Eb with capo 3 → C shape
    assert s == {"sounding": "D#", "shape": "C", "open": True}


def test_correction_parsing():
    assert _parse_label("Am") == (9, "min")
    assert _parse_label("D5") == (2, "5")
    assert _parse_label("Gsus4") == (7, "sus4")
    assert _parse_label("C#m7") == (1, "m7")
    assert _parse_label("N") == (None, None)
    assert _parse_label("xyz") == (None, None)


def test_corrections_apply_by_midpoint():
    chart = [{"start": 0.0, "end": 4.0, "label": "C", "root": 0,
              "quality": "maj", "confidence": 0.4},
             {"start": 4.0, "end": 8.0, "label": "G", "root": 7,
              "quality": "maj", "confidence": 0.9}]
    out = _apply_corrections(chart, [{"start": 0.0, "end": 4.0, "label": "Am"}])
    assert out[0]["label"] == "Am" and out[0]["corrected"]
    assert out[1]["label"] == "G" and "corrected" not in out[1]


def test_accept_tiers_are_sane():
    # A learner strumming a plain major over a dominant 7 is acceptable...
    assert "maj" in ACCEPT["7"]
    # ...but a major over a minor is not.
    assert "maj" not in ACCEPT["min"]


@pytest.fixture(scope="module")
def rendered_song(tmp_path_factory):
    d = tmp_path_factory.mktemp("song")
    spec = dict(name="tiny", tempo=100, meter=4, detune_cents=-30.0,
                keys=[(0, 32, "C major")],
                progression=[("C", 8), ("Am", 8), ("F", 8), ("G", 8)])
    y, gt = synthgt.render_song(spec)
    import soundfile as sf
    wav = os.path.join(d, "tiny.wav")
    sf.write(wav, y, synthgt.SR)
    return wav, gt


def test_end_to_end(rendered_song):
    from chordfinder.analyze import analyze_file
    from chordfinder.evaluate import score_song
    wav, gt = rendered_song
    res = analyze_file(wav)
    # Tuning must recover the -30 cent offset within a few cents.
    assert abs(res["reference_pitch"]["cents_offset"] - (-30.0)) < 6.0
    gt["wav"] = wav
    row = score_song(gt, res)
    assert row["root_acc"] > 0.85, row
    assert res["keys"][0]["tonic"] in (0, 9)  # C major or relative A minor
    # Chart JSON must be serializable as produced.
    from chordfinder.analyze import _np_safe
    json.dumps(res, default=_np_safe)
