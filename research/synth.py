"""Synthetic multitrack songs with exact labels. For checking the pipeline, NOT for real-world accuracy."""
from pathlib import Path

import numpy as np
import soundfile as sf

from agent.audio import PITCHES, QUALITIES, STEMS

SR = 44100
PROGRESSIONS = [(0, 7, 9, 5), (9, 5, 0, 7), (0, 9, 5, 7), (2, 7, 0, 0), (0, 5, 7, 0)]
DEGREE_QUALITY = {0: "maj", 2: "min", 5: "maj", 7: "maj", 9: "min"}


def _tone(midi, t, harmonics):
    f = 440 * 2 ** ((midi - 69) / 12)
    return sum(np.sin(2 * np.pi * f * h * t) / h for h in range(1, harmonics + 1))


def make_song(out_dir: Path, seed: int, bars: int = 8, bar_s: float = 2.0) -> Path:
    """Writes <out_dir>/{mixture,drums,bass,other,vocals}.wav and chords.lab."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    key, progression = int(rng.integers(12)), PROGRESSIONS[rng.integers(len(PROGRESSIONS))]
    t = np.arange(int(SR * bar_s)) / SR
    env = np.minimum(1, np.minimum(t, bar_s - t) * 50)
    beat = np.exp(-((t % 0.5) * 30))
    parts, lab = {s: [] for s in STEMS}, []
    for bar in range(bars):
        degree = progression[bar % len(progression)]
        root, quality = (key + degree) % 12, DEGREE_QUALITY[degree]
        notes = [60 + root + i for i in QUALITIES[quality]]
        parts["other"].append(sum(_tone(n, t, 3) for n in notes) * env * 0.08)
        parts["bass"].append(_tone(36 + root, t, 2) * env * 0.2)
        parts["drums"].append(rng.standard_normal(len(t)) * beat * 0.12)
        vibrato = 0.15 * np.sin(2 * np.pi * 5 * t)
        parts["vocals"].append(np.sin(2 * np.pi * np.cumsum(
            440 * 2 ** ((72 + rng.choice(notes) % 12 + vibrato - 69) / 12)) / SR) * env * 0.12)
        lab.append(f"{bar * bar_s:.3f} {(bar + 1) * bar_s:.3f} {PITCHES[root]}:{quality}")
    stems = {s: np.concatenate(v).astype(np.float32) for s, v in parts.items()}
    stems["mixture"] = sum(stems.values())
    for name, wav in stems.items():
        sf.write(out_dir / f"{name}.wav", np.stack([wav, wav], axis=1), SR, subtype="FLOAT")
    (out_dir / "chords.lab").write_text("\n".join(lab) + "\n")
    return out_dir


def make_dataset(root: Path, n: int, **kwargs) -> Path:
    for i in range(n):
        make_song(Path(root) / f"song{i:03d}", seed=i, **kwargs)
    return Path(root)
