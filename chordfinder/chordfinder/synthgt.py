"""Synthetic ground-truth songs for honest evaluation.

Since the user's catalogue is not available in this environment, we verify the
pipeline against songs we render ourselves with EXACTLY the failure modes the
task names: off-A440 tuning, harmonium/string timbre, tanpura drone sections,
tabla-style percussion, dadra (3) meter, and a final-chorus modulation.

Every song comes with a beat-exact chord chart, key map, tempo, meter and
tuning offset, so accuracy numbers are measured, not asserted. This does NOT
substitute for verification on real recordings — it bounds the pipeline from
below (a system that fails here will certainly fail on the real thing).
"""

from __future__ import annotations

import numpy as np

from .chords import PITCHES, QUALITIES

SR = 22050
RNG = np.random.default_rng(20260713)


def note_hz(pc: int, octave: int, detune_cents: float) -> float:
    midi = 12 * (octave + 1) + pc
    return 440.0 * 2 ** ((midi - 69) / 12.0) * 2 ** (detune_cents / 1200.0)


# ---------------------------------------------------------------- instruments

def harmonium(freq: float, dur: float, sr: int = SR, gain: float = 1.0):
    n = int(dur * sr)
    t = np.arange(n) / sr
    sig = np.zeros(n)
    for reed_detune in (-3.0, 3.0):  # two reeds, slightly apart — the wobble
        f = freq * 2 ** (reed_detune / 1200.0)
        for k in range(1, 9):
            sig += (1.0 / k) * np.sin(2 * np.pi * f * k * t
                                      + RNG.uniform(0, 2 * np.pi))
    vib = 1.0 + 0.002 * np.sin(2 * np.pi * 5.5 * t)
    sig *= vib
    att = min(int(0.08 * sr), n)
    env = np.ones(n)
    env[:att] = np.linspace(0, 1, att)
    rel = min(int(0.1 * sr), n)
    env[-rel:] *= np.linspace(1, 0, rel)
    return sig * env * gain * 0.06


def strings_pad(freq: float, dur: float, sr: int = SR, gain: float = 1.0):
    n = int(dur * sr)
    t = np.arange(n) / sr
    sig = np.zeros(n)
    for det in (-7.0, 0.0, 7.0):
        f = freq * 2 ** (det / 1200.0)
        for k in range(1, 7):
            sig += (1.0 / k ** 1.2) * np.sin(2 * np.pi * f * k * t
                                             + RNG.uniform(0, 2 * np.pi))
    att = min(int(0.3 * sr), n)
    env = np.ones(n)
    env[:att] = np.linspace(0, 1, att)
    rel = min(int(0.25 * sr), n)
    env[-rel:] *= np.linspace(1, 0, rel)
    return sig * env * gain * 0.04


def flute(freq: float, dur: float, sr: int = SR, gain: float = 1.0):
    n = int(dur * sr)
    t = np.arange(n) / sr
    vib = freq * (1 + 0.006 * np.sin(2 * np.pi * 5.0 * t))
    phase = 2 * np.pi * np.cumsum(vib) / sr
    sig = np.sin(phase) + 0.3 * np.sin(2 * phase) + 0.1 * np.sin(3 * phase)
    att = min(int(0.05 * sr), n)
    env = np.ones(n)
    env[:att] = np.linspace(0, 1, att)
    rel = min(int(0.08 * sr), n)
    env[-rel:] *= np.linspace(1, 0, rel)
    return sig * env * gain * 0.12


def tanpura_cycle(root_pc: int, dur: float, detune_cents: float, sr: int = SR):
    """Root/fifth drone: slow cycle pa–sa–sa–SA with long ring and shimmer."""
    out = np.zeros(int(dur * sr))
    seq = [(root_pc + 7) % 12, root_pc, root_pc, root_pc]
    octs = [2, 3, 3, 2]
    t = 0.0
    i = 0
    while t < dur:
        f = note_hz(seq[i % 4], octs[i % 4], detune_cents)
        ring = 2.2
        n = int(min(ring, dur - t) * sr)
        tt = np.arange(n) / sr
        sig = np.zeros(n)
        for k in range(1, 12):
            am = 1 + 0.15 * np.sin(2 * np.pi * (0.7 + 0.13 * k) * tt)  # jawari shimmer
            sig += (1.0 / k ** 0.9) * am * np.sin(2 * np.pi * f * k * tt)
        sig *= np.exp(-tt / 1.4) * 0.05
        i0 = int(t * sr)
        out[i0:i0 + n] += sig[:len(out) - i0]
        t += 0.55
        i += 1
    return out


def tabla_pattern(n_beats: int, tempo: float, meter: int, sr: int = SR):
    """Keherwa-ish (meter 4 → 8 strokes/bar) or dadra-ish (meter 3 → 6)."""
    beat = 60.0 / tempo
    dur = n_beats * beat
    out = np.zeros(int(dur * sr) + sr)
    # stroke grid: 2 per beat
    strokes_per_bar = meter * 2
    # pattern: bass 'ge' on 1, rim 'na' elsewhere, gap at half-bar (khali feel)
    for s in range(n_beats * 2):
        t = s * beat / 2
        pos = s % strokes_per_bar
        i0 = int(t * sr)
        if pos == 0:
            out[i0:i0 + int(0.18 * sr)] += _tabla_bass(0.18, sr) * 1.2
        elif pos == strokes_per_bar // 2:
            continue  # khali — silence marks bar structure
        else:
            g = 0.8 if pos % 2 == 0 else 0.45
            out[i0:i0 + int(0.06 * sr)] += _tabla_na(0.06, sr) * g
    return out[:int(dur * sr)]


def _tabla_na(dur: float, sr: int):
    n = int(dur * sr)
    noise = RNG.uniform(-1, 1, n)
    t = np.arange(n) / sr
    tone = np.sin(2 * np.pi * 720 * t) + 0.5 * np.sin(2 * np.pi * 1150 * t)
    return (0.5 * noise + tone) * np.exp(-t / 0.015) * 0.5


def _tabla_bass(dur: float, sr: int):
    n = int(dur * sr)
    t = np.arange(n) / sr
    f = 110 * np.exp(-t / 0.08) + 55  # pitch-bent 'ge'
    phase = 2 * np.pi * np.cumsum(f) / sr
    return np.sin(phase) * np.exp(-t / 0.09) * 0.9


# ------------------------------------------------------------------ rendering

def _suffix_to_quality(label: str) -> tuple[int | None, str | None]:
    if label == "N":
        return None, None
    for pc in sorted(range(12), key=lambda p: -len(PITCHES[p])):
        if label.startswith(PITCHES[pc]):
            rest = label[len(PITCHES[pc]):]
            q = {"": "maj", "m": "min"}.get(rest, rest)
            if q in QUALITIES:
                return pc, q
    raise ValueError(f"bad label {label}")


def render_song(spec: dict, sr: int = SR) -> tuple[np.ndarray, dict]:
    tempo, meter = spec["tempo"], spec["meter"]
    detune = spec["detune_cents"]
    beat = 60.0 / tempo
    total_beats = sum(b for _, b, *_ in spec["progression"])
    dur = total_beats * beat
    out = np.zeros(int(dur * sr) + sr)

    gt_chords = []
    t_beats = 0
    for item in spec["progression"]:
        label, n_beats = item[0], item[1]
        style = item[2] if len(item) > 2 else "chords"
        t0, t1 = t_beats * beat, (t_beats + n_beats) * beat
        gt_chords.append({"start": round(t0, 3), "end": round(t1, 3),
                          "label": label, "style": style})
        pc, q = _suffix_to_quality(label)
        i0 = int(t0 * sr)
        seg_dur = t1 - t0
        if style == "drone" and pc is not None:
            sig = tanpura_cycle(pc, seg_dur, detune, sr)
            out[i0:i0 + len(sig)] += sig
            mel = _melody_over(pc, q or "5", seg_dur, detune, sr)
            out[i0:i0 + len(mel)] += mel
        elif pc is not None:
            ivs = sorted(QUALITIES[q])
            inst = strings_pad if spec.get("pad") and style == "pad" else harmonium
            # restrike each bar
            tt = 0.0
            while tt < seg_dur - 1e-6:
                bar_dur = min(meter * beat, seg_dur - tt)
                for k, iv in enumerate(ivs):
                    octv = 3 if k == 0 else 4
                    f = note_hz((pc + iv) % 12, octv, detune)
                    sig = inst(f, bar_dur, sr)
                    j0 = i0 + int(tt * sr)
                    out[j0:j0 + len(sig)] += sig
                # bass root
                fb = note_hz(pc, 2, detune)
                sig = harmonium(fb, bar_dur, sr, gain=0.8)
                j0 = i0 + int(tt * sr)
                out[j0:j0 + len(sig)] += sig
                tt += bar_dur
            if spec.get("melody", True):
                mel = _melody_over(pc, q, seg_dur, detune, sr)
                out[i0:i0 + len(mel)] += mel
        t_beats += n_beats

    if spec.get("tabla", True):
        perc = tabla_pattern(total_beats, tempo, meter, sr)
        out[:len(perc)] += perc * spec.get("tabla_gain", 1.0)

    out = out[:int(dur * sr)]
    peak = np.abs(out).max()
    out = out / peak * 0.9 if peak > 0 else out

    gt = {
        "name": spec["name"],
        "tempo": tempo, "meter": meter,
        "detune_cents": detune,
        "duration": round(dur, 2),
        "keys": [{"start": round(a * beat, 2), "end": round(b * beat, 2),
                  "key": k} for a, b, k in spec["keys"]],
        "chords": gt_chords,
        "difficulty": spec.get("difficulty", ""),
    }
    return out.astype(np.float32), gt


def _melody_over(pc: int, q: str, dur: float, detune: float, sr: int):
    out = np.zeros(int(dur * sr))
    scale = sorted({(pc + iv) % 12 for iv in QUALITIES.get(q, {0, 4, 7})}
                   | {(pc + 2) % 12, (pc + 9) % 12})
    t = 0.0
    cur = pc
    while t < dur - 0.3:
        note_dur = RNG.choice([0.3, 0.45, 0.6, 0.9])
        note_dur = min(note_dur, dur - t)
        cur = scale[int(RNG.integers(len(scale)))] if RNG.random() < 0.6 else cur
        f = note_hz(cur, 5, detune)
        sig = flute(f, note_dur, sr, gain=0.7)
        i0 = int(t * sr)
        out[i0:i0 + len(sig)] += sig[:len(out) - i0]
        t += note_dur
    return out


# ------------------------------------------------------------------ the set

def catalogue() -> list[dict]:
    """Six songs, ordered easy → hard, each targeting stated failure modes."""
    return [
        dict(name="01_seedha_sadha", tempo=96, meter=4, detune_cents=0.0,
             difficulty="baseline: in tune, clean 4/4, pop progression",
             keys=[(0, 64, "G major")],
             progression=[("G", 8), ("Em", 8), ("C", 8), ("D", 8),
                          ("G", 8), ("Em", 8), ("C", 8), ("D", 8)]),
        dict(name="02_purani_tape", tempo=88, meter=4, detune_cents=-38.0,
             difficulty="38 cents flat (tape drift) + harmonium timbre",
             keys=[(0, 64, "A minor")],
             progression=[("Am", 8), ("F", 8), ("C", 8), ("G", 8),
                          ("Am", 8), ("Dm", 8), ("E", 8), ("Am", 8)]),
        dict(name="03_shant_drone", tempo=72, meter=4, detune_cents=22.0,
             difficulty="long tanpura drone sections; chord is implied not played",
             tabla_gain=0.5,
             keys=[(0, 80, "D major")],
             progression=[("D5", 16, "drone"), ("D", 8), ("Gsus2", 8),
                          ("A", 8), ("D", 8), ("D5", 16, "drone"),
                          ("Bm", 8), ("D5", 8, "drone")]),
        dict(name="04_modulation_wala", tempo=104, meter=4, detune_cents=-15.0,
             difficulty="final chorus modulates up a whole step",
             keys=[(0, 64, "D minor"), (64, 96, "E minor")],
             progression=[("Dm", 8), ("A#", 8), ("F", 8), ("C", 8),
                          ("Dm", 8), ("A#", 8), ("F", 8), ("C", 8),
                          ("Em", 8), ("C", 8), ("G", 8), ("D", 8)]),
        dict(name="05_dadra_teen", tempo=132, meter=3, detune_cents=10.0,
             difficulty="dadra (3) meter, sus/7th colour chords",
             keys=[(0, 72, "E minor")],
             progression=[("Em", 6), ("Asus4", 6), ("Em", 6), ("D", 6),
                          ("Em", 6), ("Cmaj7", 6), ("D", 6), ("Em", 6),
                          ("Em", 6), ("Asus4", 6), ("D", 6), ("Em", 6)]),
        dict(name="06_mushkil_mix", tempo=112, meter=4, detune_cents=-27.0,
             difficulty="dense: pad+harmonium+busy tabla, fast changes, drone bridge",
             pad=True, tabla_gain=1.4,
             keys=[(0, 88, "C major")],
             progression=[("C", 4), ("Am", 4), ("F", 4), ("G", 4),
                          ("C", 4), ("Am", 4), ("Dm", 4), ("G", 4),
                          ("F", 4), ("G", 4), ("Em", 4), ("Am", 4),
                          ("C5", 8, "drone"),
                          ("F", 4), ("G", 4), ("C", 8),
                          ("Am", 4), ("G", 4), ("F", 4), ("G", 4)]),
    ]


def build_all(out_dir: str) -> list[dict]:
    import json
    import os

    import soundfile as sf
    os.makedirs(out_dir, exist_ok=True)
    gts = []
    for spec in catalogue():
        y, gt = render_song(spec)
        wav = os.path.join(out_dir, spec["name"] + ".wav")
        sf.write(wav, y, SR)
        gt["wav"] = wav
        with open(os.path.join(out_dir, spec["name"] + ".gt.json"), "w") as f:
            json.dump(gt, f, indent=1)
        gts.append(gt)
        print(f"rendered {spec['name']} ({gt['duration']}s)")
    return gts
