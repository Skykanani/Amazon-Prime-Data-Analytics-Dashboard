"""Score detected charts against ground truth. Numbers, not vibes.

Three tiers, sampled on a 100 ms grid, duration-weighted:
- root:       detected root pitch-class == truth (N==N counts; drone "X5"
              matches any detected chord with root X — the root IS the drone).
- acceptable: root correct AND quality compatible for a rhythm guitarist
              (maj≈maj7≈7≈sus2≈sus4 on the same root ... a learner strumming G
              over G7 is not wrong; min≈m7; drone "5" accepts maj/min/sus too
              since the third is implied, but a WRONG third fails root anyway).
- strict:     exact label match.

Also checks: tuning error (cents), meter, and whether each true modulation was
detected within ±12 s. Calibration: mean confidence on correct vs wrong
segments — the whole point of the confidence display is that these differ.
"""

from __future__ import annotations

import json
import os

import numpy as np

from .chords import PITCHES

ACCEPT = {
    "maj": {"maj", "maj7", "7", "sus2", "sus4", "5"},
    "min": {"min", "m7", "sus2", "sus4", "5"},
    "7": {"7", "maj"}, "maj7": {"maj7", "maj"}, "m7": {"m7", "min"},
    "sus2": {"sus2", "maj", "min", "5"}, "sus4": {"sus4", "maj", "min", "5"},
    "5": {"5", "maj", "min", "sus2", "sus4", "m7", "maj7", "7"},
}


def _parse(label: str):
    if label == "N":
        return None, None
    for pc in sorted(range(12), key=lambda p: -len(PITCHES[p])):
        if label.startswith(PITCHES[pc]):
            rest = label[len(PITCHES[pc]):]
            return pc, {"": "maj", "m": "min"}.get(rest, rest)
    return None, None


def _at(segments, t, key_start="start", key_end="end"):
    for s in segments:
        if s[key_start] <= t < s[key_end]:
            return s
    return None


def score_song(gt: dict, analysis: dict) -> dict:
    grid = np.arange(0, gt["duration"], 0.1)
    boundaries = np.array([c["start"] for c in gt["chords"][1:]])
    n_root = n_accept = n_strict = n_total = 0
    conf_correct, conf_wrong = [], []
    for t in grid:
        true_seg = _at(gt["chords"], t)
        det_seg = _at(analysis["chart"], t)
        if true_seg is None:
            continue
        n_total += 1
        # Calibration stats skip ±0.3 s around true boundaries: a half-beat of
        # smear there is inevitable and would pollute the conf-when-wrong
        # number, which must reflect genuine mislabels. Accuracy counts all.
        near_boundary = len(boundaries) and np.min(np.abs(boundaries - t)) < 0.3
        t_pc, t_q = _parse(true_seg["label"])
        d_pc = det_seg.get("root") if det_seg else None
        d_q = det_seg.get("quality") if det_seg else None
        root_ok = (t_pc == d_pc)
        accept_ok = root_ok and (t_q is None or (d_q in ACCEPT.get(t_q, {t_q})))
        strict_ok = root_ok and t_q == d_q
        n_root += root_ok
        n_accept += accept_ok
        n_strict += strict_ok
        if det_seg and det_seg.get("confidence") is not None and not near_boundary:
            (conf_correct if accept_ok else conf_wrong).append(det_seg["confidence"])

    # modulation detection
    true_keys = gt["keys"]
    det_keys = analysis.get("keys", [])
    mods_found, mods_total = 0, max(0, len(true_keys) - 1)
    for i in range(1, len(true_keys)):
        t_change = true_keys[i]["start"]
        for j in range(1, len(det_keys)):
            if abs(det_keys[j]["start"] - t_change) <= 12.0:
                mods_found += 1
                break

    spurious = 0
    for j in range(1, len(det_keys)):
        t_det = det_keys[j]["start"]
        if not any(abs(true_keys[i]["start"] - t_det) <= 12.0
                   for i in range(1, len(true_keys))):
            spurious += 1

    tune_err = abs(analysis["reference_pitch"]["cents_offset"]
                   - gt["detune_cents"])
    # ±50c wraparound (offset is only defined mod 100 cents)
    tune_err = min(tune_err, abs(100 - tune_err))

    return {
        "song": gt["name"],
        "difficulty": gt.get("difficulty", ""),
        "root_acc": round(n_root / max(n_total, 1), 3),
        "acceptable_acc": round(n_accept / max(n_total, 1), 3),
        "strict_acc": round(n_strict / max(n_total, 1), 3),
        "tuning_error_cents": round(tune_err, 1),
        "meter_detected": analysis["meter"]["beats_per_bar"],
        "meter_true": gt["meter"],
        "meter_ok": analysis["meter"]["beats_per_bar"] == gt["meter"],
        "modulations_detected": f"{mods_found}/{mods_total}",
        "spurious_modulations": spurious,
        "mean_conf_when_correct": round(float(np.mean(conf_correct)), 3)
        if conf_correct else None,
        "mean_conf_when_wrong": round(float(np.mean(conf_wrong)), 3)
        if conf_wrong else None,
        "n_grid": n_total,
    }


def run_eval(songs_dir: str, analysis_dir: str, report_path: str) -> list[dict]:
    from .analyze import analyze_file, song_id
    rows = []
    for f in sorted(os.listdir(songs_dir)):
        if not f.endswith(".gt.json"):
            continue
        with open(os.path.join(songs_dir, f)) as fh:
            gt = json.load(fh)
        aj = os.path.join(analysis_dir, song_id(gt["wav"]) + ".json")
        if os.path.exists(aj):
            with open(aj) as fh:
                analysis = json.load(fh)
        else:
            analysis = analyze_file(gt["wav"])
        rows.append(score_song(gt, analysis))

    with open(report_path, "w") as fh:
        json.dump(rows, fh, indent=1)
    _print_table(rows)
    return rows


def _print_table(rows: list[dict]) -> None:
    cols = ["song", "root_acc", "acceptable_acc", "strict_acc",
            "tuning_error_cents", "meter_ok", "modulations_detected",
            "mean_conf_when_correct", "mean_conf_when_wrong"]
    print("\t".join(cols))
    for r in rows:
        print("\t".join(str(r[c]) for c in cols))
    if rows:
        for k in ("root_acc", "acceptable_acc", "strict_acc"):
            print(f"mean {k}: {np.mean([r[k] for r in rows]):.3f}")
