"""Audio loading and source separation."""

from __future__ import annotations

import os

import librosa
import numpy as np

SR = 22050

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".opus", ".wma"}


def list_audio_files(folder: str) -> list[str]:
    out = []
    for root, _dirs, files in os.walk(folder):
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() in AUDIO_EXTS:
                out.append(os.path.join(root, f))
    return out


def load(path: str, sr: int = SR) -> tuple[np.ndarray, int]:
    y, sr = librosa.load(path, sr=sr, mono=True)
    # Trim leading/trailing digital silence but remember the offset so all
    # reported timestamps still refer to the original file.
    return y, sr


def separate_hpss(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Harmonic/percussive split. margin>1 pushes tabla transients harder out of
    the harmonic component at the cost of some attack energy."""
    y_harm, y_perc = librosa.effects.hpss(y, margin=(1.0, 3.0))
    return y_harm, y_perc


def separate_demucs(path: str, sr: int = SR):
    """Optional: Demucs stem separation. Returns (harmony, percussion) at `sr`,
    or None if demucs is unavailable. Harmony = other + bass (vocals excluded:
    melody smears the chroma; drums excluded). Costs minutes per song on CPU."""
    try:
        import torch
        from demucs.apply import apply_model
        from demucs.pretrained import get_model
        model = get_model("htdemucs")  # downloads weights on first use
    except Exception as e:
        # Covers demucs not installed AND weight download failing (offline /
        # firewalled). Analysis must degrade to HPSS, never crash.
        print(f"  demucs unavailable ({type(e).__name__}), falling back to HPSS")
        return None
    model.eval()
    wav, in_sr = librosa.load(path, sr=model.samplerate, mono=False)
    if wav.ndim == 1:
        wav = np.stack([wav, wav])
    with torch.no_grad():
        stems = apply_model(model, torch.tensor(wav, dtype=torch.float32)[None],
                            device="cpu", progress=False)[0].numpy()
    names = model.sources  # ['drums','bass','other','vocals']
    idx = {n: i for i, n in enumerate(names)}
    harmony = stems[idx["other"]].mean(0) + stems[idx["bass"]].mean(0)
    perc = stems[idx["drums"]].mean(0)
    harmony = librosa.resample(harmony, orig_sr=model.samplerate, target_sr=sr)
    perc = librosa.resample(perc, orig_sr=model.samplerate, target_sr=sr)
    return harmony, perc
