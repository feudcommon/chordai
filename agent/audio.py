"""Pretrained / signal-processing baselines. Each is a plain function so a custom model can replace it."""
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

SR = 22050
HOP = 512
STEMS = ("drums", "bass", "other", "vocals")
PITCHES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
QUALITIES = {"maj": (0, 4, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10),
             "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10)}


def separate_stems(audio_path: Path, out_dir: Path, model: str = "htdemucs") -> dict[str, str]:
    """Run Demucs. The first run downloads the pretrained weights."""
    cmd = [sys.executable, "-m", "demucs", "-n", model, "-o", str(out_dir), str(audio_path)]
    done = subprocess.run(cmd, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError(f"Demucs failed: {done.stderr.strip()[-500:]}")
    folder = out_dir / model / audio_path.stem
    stems = {s: str(folder / f"{s}.wav") for s in STEMS}
    missing = [s for s, p in stems.items() if not Path(p).is_file()]
    if missing:
        raise RuntimeError(f"Demucs did not write these stems: {', '.join(missing)}")
    return stems


def harmonic_mix(stems: dict[str, str], out_path: Path) -> Path:
    """bass + other: drops vocals and drums, which blur the chroma."""
    bass, _ = librosa.load(stems["bass"], sr=SR)
    other, _ = librosa.load(stems["other"], sr=SR)
    n = min(len(bass), len(other))
    sf.write(out_path, bass[:n] + other[:n], SR, subtype="FLOAT")
    return out_path


def _templates():
    labels, rows = [], []
    for quality, intervals in QUALITIES.items():
        for root, name in enumerate(PITCHES):
            row = np.zeros(12)
            row[[(root + i) % 12 for i in intervals]] = 1
            labels.append(f"{name}:{quality}")
            rows.append(row / np.linalg.norm(row))
    return labels, np.array(rows)


def _smooth(scores: np.ndarray, switch_penalty: float) -> list[int]:
    """Viterbi over (segments, labels) with a flat cost for changing chord."""
    best = scores[0].copy()
    back = np.zeros(scores.shape, dtype=int)
    for t in range(1, len(scores)):
        jump = int(best.argmax())
        stay = best >= best[jump] - switch_penalty
        back[t] = np.where(stay, np.arange(len(best)), jump)
        best = np.where(stay, best, best[jump] - switch_penalty) + scores[t]
    path = [int(best.argmax())]
    for t in range(len(scores) - 1, 0, -1):
        path.append(int(back[t][path[-1]]))
    return path[::-1]


def transcribe_chords(audio_path: Path, switch_penalty: float = 0.15) -> dict:
    """Beat-synchronous chroma template matching. Returns chords, tempo and duration."""
    y, _ = librosa.load(audio_path, sr=SR)
    duration = len(y) / SR
    if duration == 0 or not np.any(y):
        return {"chords": [], "tempo_bpm": None, "duration_s": round(duration, 2), "chroma_mean": [0.0] * 12}
    chroma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP)
    tempo, beats = librosa.beat.beat_track(y=y, sr=SR, hop_length=HOP)
    tempo = float(np.atleast_1d(tempo)[0])
    n = chroma.shape[1]
    if len(beats) < 4:  # no usable beat grid: fixed half-second segments
        beats = np.arange(0, n, int(0.5 * SR / HOP))
    edges = np.unique(np.concatenate([[0], beats, [n]])).astype(int)
    segments = np.array([np.median(chroma[:, a:b], axis=1) for a, b in zip(edges[:-1], edges[1:])])
    energy = np.array([np.abs(y[a * HOP:b * HOP]).mean() if a * HOP < len(y) else 0.0
                       for a, b in zip(edges[:-1], edges[1:])])

    labels, templates = _templates()
    norms = np.linalg.norm(segments, axis=1, keepdims=True)
    scores = (segments / np.maximum(norms, 1e-9)) @ templates.T
    # four-note templates absorb noise, so they must win by a margin
    scores -= np.array([0.03 if label.split(":")[1] in ("7", "maj7", "min7") else 0.0 for label in labels])
    silent = energy < 0.02 * energy.max()
    scores = np.hstack([scores, np.where(silent, 2.0, 0.0)[:, None]])
    labels.append("N")
    path = _smooth(scores, switch_penalty)

    times = np.minimum(librosa.frames_to_time(edges, sr=SR, hop_length=HOP), duration)
    chords = []
    for i, index in enumerate(path):
        start, end = float(times[i]), float(times[i + 1])
        fit = float(min(scores[i, index], 1.0))
        if chords and chords[-1]["label"] == labels[index]:
            chords[-1]["end"] = round(end, 2)
            chords[-1]["_fits"].append(fit)
        else:
            chords.append({"start": round(start, 2), "end": round(end, 2),
                           "label": labels[index], "_fits": [fit]})
    for chord in chords:
        chord["template_fit"] = round(float(np.mean(chord.pop("_fits"))), 2)  # not a probability
    return {"chords": chords, "tempo_bpm": round(tempo, 1) if tempo else None,
            "duration_s": round(duration, 2), "chroma_mean": chroma.mean(axis=1).round(4).tolist()}


def transcribe_notes(audio_path: Path) -> list[dict]:
    """Basic Pitch polyphonic note transcription."""
    from basic_pitch.inference import predict

    _, _, events = predict(str(audio_path))
    notes = [{"start": round(float(s), 3), "end": round(float(e), 3), "pitch": int(p),
              "amplitude": round(float(a), 3)} for s, e, p, a, _ in events]
    return sorted(notes, key=lambda n: (n["start"], n["pitch"]))
