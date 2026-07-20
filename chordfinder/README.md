# Bollywood Chord Finder

Put on a Hindi film song you own, get a chord chart you can actually play
tonight: a capo position that turns it into open shapes, the sounding chords
alongside, and an honest per-chord signal about which parts are guesses.

Runs entirely locally on your own audio files. Nothing is streamed, downloaded,
or scraped.

## Status — read this first

**Verified on synthetic ground truth. NOT yet verified on real Bollywood
recordings.** This tool was built in an environment that had no access to the
user's music folder, so verification was done against six rendered test songs
engineered to reproduce the stated failure modes of this material — off-A440
tuning (down to −38 cents), harmonium timbre, tanpura drone sections, tabla
percussion, dadra (3-beat) meter, and a final-chorus modulation — each with a
beat-exact ground-truth chart. Those numbers are real measurements
(`python -m chordfinder eval`), but synthetic audio is cleaner than a 1970s
film mix. **Treat every chart as a candidate until you've A/B-checked it in
the practice UI.** That is what the practice mode is for, and why it exists.

Measured on the synthetic set (duration-weighted, 100 ms grid):

| song | challenge | root correct | exact label | tuning err | modulation |
|---|---|---|---|---|---|
| 01 | clean 4/4 baseline | 98% | 98% | 1c | — |
| 02 | 38c flat + harmonium | 92% | 92% | 0c | — |
| 03 | tanpura drones | 90% | 63% | 1c | no false alarm |
| 04 | final-chorus key lift | 100% | 100% | 1c | found (0 spurious) |
| 05 | dadra 3-beat | 84% | 84% | 1c | — |
| 06 | dense mix | 86% | 78% | 1c | — |
| **mean** | | **92%** | **86%** | | |

Known failures, deliberately not tuned away:

- **Meter**: the 3-beat (dadra) song is reported as 4 — the beat tracker locks
  at a 3:2 tempo ratio. Meter confidence is shown in the UI; distrust it.
- **Melody over drone**: a flute line outlining B–D–A over a D drone gets
  labeled Bm7 at high confidence. Arguably that's what the passage *implies*,
  but the ground truth says drone, so it counts as a miss. Only your ear
  settles these — loop the section and A/B it.
- **Confidence is informative but not a guarantee**: mean confidence when
  wrong is 0.6–0.9 vs 0.9–1.0 when correct. Low confidence reliably means
  "verify by ear"; high confidence usually — not always — means right.

## Quickstart

```bash
pip install -r requirements.txt
python -m chordfinder analyze ~/Music/hindi     # writes ~/Music/hindi/.chordfinder/
python -m chordfinder serve ~/Music/hindi       # practice UI at http://127.0.0.1:8765
```

Optional (better separation, minutes per song on CPU):

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cpu
pip install demucs
python -m chordfinder analyze ~/Music/hindi --separate demucs
```

To reproduce the evaluation:

```bash
python -m chordfinder synth /tmp/testsongs
python -m chordfinder analyze /tmp/testsongs
python -m chordfinder eval /tmp/testsongs
```

## The practice UI (the point of the whole tool)

- **A/B the chart against the record.** A chord track is synthesized from the
  chart (Karplus-Strong strums, rendered at the recording's *detected*
  reference pitch, not A440) and plays in sync with the original. Drag the mix
  slider toward "Chords": if the strums clash, the chart is wrong right there.
- **Loop any section** (click the structure bar, or shift-click two chords)
  and **slow to 0.75×/0.5× without pitch change** (browser time-stretch).
- **Confidence on every chord**: ✓ green ≥80%, ~ amber 55–80%, red dashed
  "**? verify by ear**" below 55%. Drone-anchored passages say
  "drone — 3rd implied" instead of pretending a triad was played.
- **Double-click any chord to correct it.** Corrections are saved to a sidecar
  JSON next to the analysis, the chord track re-renders immediately, and your
  fix survives re-serving. This is the semi-automatic loop: the tool proposes,
  your ear disposes.
- Capo card up top; big labels are the **shapes you finger**, small text the
  sounding chord. Structure letters (A, B, C…) mark repeated material — learn
  each letter once. The intro/mukhda/antara names are labeled guesses.

## How it works, and what each choice costs

1. **Reference pitch first** (`tuning.py`). Fractional-semitone offset from
   A440 via pitch-class histogram; the chroma is computed against the
   corrected reference and the chord track renders at it. Skipping this
   shifted charts wholesale on detuned material (measured: mean root accuracy
   0.63 → 0.87 just from fixing a unit bug here — see notes.md).
2. **Source separation** (`audio_io.py`). Default: harmonic/percussive split
   (librosa HPSS, margin 3) — harmonic feeds chroma/key, percussive feeds beat
   tracking, which keeps tabla transients out of the harmony and sustained
   reeds out of the onset envelope. Cost: sub-second, some attack smearing.
   Optional: Demucs htdemucs stems (`--separate demucs`), which additionally
   removes *vocals* from the harmony estimate — melisma is the main chroma
   polluter on this material. Cost: ~2 GB of Torch, minutes per song on CPU,
   and separation artifacts can thin sustained harmonium. If Demucs or its
   weight download is unavailable the code degrades to HPSS and says so.
   Note: the Demucs path itself is NOT verified end-to-end (the build
   environment blocked the model-weight download); the fallback path is.
3. **Chords** (`chords.py`): tuning-corrected CQT chroma → half-beat windows →
   weighted templates → Viterbi. The vocabulary is chosen for this music:
   maj, min, sus2, sus4, dominant/major/minor 7ths, an explicit **"5" drone
   state** (root+fifth, no third) and an explicit **N** (no chord/unclear).
   A post-check relabels any chord whose defining colour tone is barely
   present as a drone rather than fabricating a third. Confidence = HMM
   posterior margin at the *root* level; quality certainty is reported
   separately ("it's A-something" can be solid while "sus2 vs major" is not).
   **Deliberately not a pretrained chord CNN**: those are trained on Western
   pop and force maj/min triads onto exactly the passages where this material
   needs "drone" or "unclear".
4. **Key & modulation** (`key.py`): tracks the diatonic *pitch set* (key
   signature) over a 16 s window with hysteresis, then names tonic/mode per
   span (relative major/minor is reported, since Dm-vs-F is often genuinely
   ambiguous). Sub-12 s excursions merge into whichever neighbour the audio
   supports — passing tonicisations don't count as modulations.
5. **Structure** (`structure.py`): novelty on a beat-sync self-similarity
   matrix + clustering. Cluster letters are trustworthy ("same music"); the
   Hindi section names are position heuristics, labeled as guesses.
6. **Capo** (`capo.py`): exhaustive 0–7 search maximizing duration-weighted
   open-shape playability. Ties break to the lower fret.

## The weak links, named

1. **Chord recognition is chroma-template matching** — the weakest component.
   It cannot hear voicings, octave doubling tricks, or "the sitar implied the
   third". Expect ~80–90% root accuracy on clean mixes and worse on dense
   ones; the confidence display and the A/B loop are the mitigation, not a
   promise of correctness.
2. **Meter detection** is a 3-vs-4 accent autocorrelation and it measurably
   fails on dadra. The bar grid in the chart can therefore be misaligned even
   when the chords are right.
3. **Section naming** is a guess by construction (no lyrics, no vocal ID).

## Honest ceiling & the intended workflow

Fully automatic, trustworthy charts for this catalogue are **not** achievable
with this approach — probably not with any current approach, on drone-anchored
and melody-implied harmony where even skilled listeners disagree. The design
target is instead: **the tool gets you 85–90% of the way in seconds, marks the
doubtful 10–15% honestly, and makes checking and fixing those parts fast**
(loop + slow + A/B + double-click-to-correct). Your corrections are stored per
song; a future step could learn per-arranger priors from them, but that is not
built yet.

## Repo layout

```
chordfinder/            the package (analysis, server, CLI)
static/index.html       practice UI (vanilla JS, no build step)
tests/                  pytest suite incl. an end-to-end run on rendered audio
notes.md                decision log, dead ends, measured accuracy per session
```
