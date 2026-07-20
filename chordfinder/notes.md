# notes.md — Bollywood Chord Finder

Read this first at the start of every session. Update before stopping.

## Session 1 — 2026-07-13

### Environment reality check (IMPORTANT)
- **The user's song folder does NOT exist in this environment.** This is a remote
  ephemeral container; a full filesystem scan found zero audio files. The repo it
  was launched in is an unrelated Power BI dashboard repo.
- Consequence: the "hand-verify 6 songs from my folder" step is **impossible here**.
  Decision: build + verify against *synthetic ground-truth songs* engineered to
  reproduce the stated failure modes (off-A440 tuning, drone sections, harmonium
  timbre, tabla percussion, final-chorus modulation). Report those numbers honestly
  as synthetic, and ship a one-command local run path for the real catalogue.
- Verification status on real Bollywood recordings: **not verified yet.**

### Architecture decisions
- Python 3.11, librosa 0.11 for analysis (CQT chroma, HPSS, beat tracking).
  Chose librosa over madmom (install is broken on modern numpy/py3.11) and over
  chordino/vamp (binary plugin host, fragile to ship).
- Chord recognition: **transparent template + Viterbi (HMM) system, NOT a
  pretrained Western-pop chord net.** Rationale: the user's core complaint is that
  pop-trained models force maj/min triads onto drone/modal material. A template
  system lets us include drone ("5", no-third), sus2/sus4, 7th states and an
  explicit N/ambiguous state, and gives an honest, interpretable confidence
  (posterior margin). Weak link: it is still chroma matching — dense melisma and
  heavy strings can fool it. Named in README.
- Separation: HPSS (harmonic → chroma/key, percussive → beats) always available.
  Demucs (htdemucs, CPU) optional behind `--separate demucs`: better isolation of
  the harmony bed, costs minutes per song on CPU + can thin sustained harmonium.
- Tuning: estimate global reference pitch first (CQT fractional-bin histogram →
  cents offset → report Hz); chroma is computed with that tuning correction.
- Key/modulation: sliding-window Krumhansl-Kessler, median-filtered, sustained
  change ≥ 8 s = modulation with timestamp.
- Structure: SSM novelty boundaries + segment clustering; section names
  (intro/mukhda/antara/bridge) are heuristic guesses from position/repetition and
  are labeled as guesses in the UI.
- Capo: enumerate 0–7, duration-weighted open-shape playability score, output
  shape names + sounding chords.
- Practice mode (the must-have): FastAPI server + single-page UI. A/B mix slider
  between original and a synthesized chord track rendered from the chart
  (Karplus-Strong strums), section looping, 0.5x/0.75x time-stretch pre-rendered
  server-side (librosa phase vocoder), per-chord confidence colors with
  "verify by ear" marking, click-to-correct with corrections saved to sidecar JSON.

### Dead ends / risks
- madmom: not attempted (known incompatible with numpy 2.x).
- Time-signature detection is the least trustworthy component: implemented as
  3-vs-4 accent autocorrelation with a confidence ratio; keherwa (8) vs 4/4 is
  reported as 4/4. Honest cap: expect it to be wrong on dadra vs 6/8 feels.

### Per-song accuracy (synthetic ground truth) — milestone 1, 2026-07-13
Duration-weighted, 100 ms grid. root = root pitch-class correct;
strict = exact label. Numbers from `python -m chordfinder eval`:

| song | root | strict | tuning err | meter | modulation |
|---|---|---|---|---|---|
| 01_seedha_sadha (baseline) | 0.983 | 0.983 | 1c | ok | — |
| 02_purani_tape (-38c, harmonium) | 0.922 | 0.922 | 0c | ok | — |
| 03_shant_drone (tanpura drones) | 0.903 | 0.628 | 1c | ok | — |
| 04_modulation_wala (+2 semitone lift) | 0.996 | 0.996 | 1c | ok | 1/1 |
| 05_dadra_teen (3/4) | 0.835 | 0.835 | 1c | **wrong (4)** | — |
| 06_mushkil_mix (dense) | 0.856 | 0.778 | 1c | ok | — |
| **mean** | **0.916** | **0.857** | | | |

### Bugs found and fixed (with measured impact)
- `estimate_tuning(bins_per_octave=36)` returns fractions of a 1/3-semitone
  bin → detunings beyond ±16.7c wrapped around. Mean root acc 0.63 → 0.87
  after fixing units. THE classic silent-garbage bug the task warned about.
- Key window ~5 s tracked the local chord, not the key → modulation missed.
  Time-based 16 s window fixed it (1/1 again).
- Half-beat chroma resolution (subdivided beat frames, self_bias 0.88→0.92):
  dadra song 0.62 → 0.84 root (beat tracker locks 3:2 on dadra; finer frames
  limit the damage).
- Drone honesty check: if the quality-defining tone is < 0.45× the root+fifth
  energy, relabel as "X5 (drone — implied)". Threshold 0.45 chosen on this
  synthetic set — disclosed, not hidden. Sevenths prior 0.97→0.94 (harmonium's
  7th partial fakes a b7; caused Em→Em7).

### Known remaining failures (NOT tuned away — documented)
- Dadra/3-beat meter still detected as 4 (beat-tracker 3:2 lock). Meter
  confidence is exposed; UI carries the caveat.
- Melody-over-drone can yield a confident wrong root (03: Bm7 @ conf 0.98
  where truth is D5 with melody outlining B–D–A). Genuinely ambiguous to ears
  too; this is part of the honest ceiling, fixed only by the user's ear via
  the A/B feature.
- Calibration is imperfect: mean conf-when-wrong ~0.6–0.9 vs ~0.9–0.99 when
  correct. Gap exists but is not a clean separator on smeared material.

### Milestone 2/3 additions (same session)
- Key detection rewritten twice, both times from measured failures:
  (a) tonic-first KK tracking with a ~5 s window followed the local chord;
  (b) with a 16 s window, relative-key ambiguity (Dm vs F) and single-pc ties
  (D-set vs G-set differ only by C/C#) caused fake modulations at song starts
  and over drones. Final design: track the diatonic pitch SET with hysteresis
  (switch margin 0.04; measured real-modulation gap ≈0.25 vs tie gap ≤0.034),
  then merge sub-12 s spans into whichever neighbour scores higher over that
  span (backward-only merging swallowed the real final-chorus lift via an
  F→C→G transition artifact). Result: 1/1 modulations, 0 spurious across set.
- Tonic naming within a span still picks the relative (F maj vs D min; both
  reported via "relative" field). Eval scores modulation timestamps, not names.
- Server + UI built and exercised end-to-end: API round-trip, chord-track
  render (66.7 s track for 66.7 s song), correction apply/clear, headless
  Chromium screenshots light+dark, section-click loop works. Audio *playback*
  not audible in this environment — verified by construction only.
- Demucs: installs, but weight download is blocked by this environment's
  proxy (403). Failure now degrades to HPSS with a message (was: crash).
  Demucs path is therefore NOT verified end-to-end; the fallback is.
- Capo test taught me the scorer prefers capo 1 (D/Bm/G/A) over capo 3
  (C/Am/F/G) for an Eb-major song — one barre either way; both defensible.
- pytest suite: 8 passing, includes end-to-end on a rendered song (tuning
  recovery within 6 cents asserted).

### Fresh-context verification (end of session 1)
A fresh-context subagent independently re-ran synth→analyze→eval in a clean
directory and audited every quantitative claim in README/notes: all 18 checks
VERIFIED (eval numbers digit-for-digit, pytest 8/8, server round-trip incl.
corrections apply/revert, drone labels, verify_by_ear flags, no overclaiming).
Its one nit — demucs-unverified caveat missing from README — is now fixed.

### Open questions for the user
- Where is the song folder? Needed for real verification. Tool runs locally:
  `python -m chordfinder analyze <folder> && python -m chordfinder serve <folder>`.
