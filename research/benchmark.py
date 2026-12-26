"""
Compare baselines and custom checkpoints on the same labelled tracks.
python -m research.benchmark chords     --data DIR [--checkpoint chords.pt]
python -m research.benchmark separation --data DIR [--checkpoint sep.pt] [--demucs]
"""
import argparse
import json
import tempfile
from functools import partial
from pathlib import Path

import librosa
import numpy as np

from agent import audio

from .infer import chords_with_transformer, separate_with_unet
from .labels import frame_labels, read_lab

GRID = 0.05


def si_sdr(estimate: np.ndarray, target: np.ndarray) -> float:
    n = min(len(estimate), len(target))
    e, t = estimate[:n] - estimate[:n].mean(), target[:n] - target[:n].mean()
    scaled = (e @ t) / (t @ t + 1e-9) * t
    return float(10 * np.log10((scaled @ scaled + 1e-9) / ((e - scaled) @ (e - scaled) + 1e-9)))


def chord_scores(predicted: list[dict], reference: list[tuple]) -> dict:
    """Share of reference time labelled correctly (exact label, and root only)."""
    n = int(round(max(end for _, end, _ in reference) / GRID))
    ref = frame_labels(reference, n, GRID)
    est = frame_labels([(c["start"], c["end"], c["label"]) for c in predicted], n, GRID)
    return {"exact": float(np.mean([a == b for a, b in zip(ref, est)])),
            "root": float(np.mean([a.split(":")[0] == b.split(":")[0] for a, b in zip(ref, est)]))}


def benchmark_chords(tracks, systems) -> dict:
    results = {}
    for name, system in systems.items():
        scores = [chord_scores(system(t / "mixture.wav")["chords"], read_lab(t / "chords.lab")) for t in tracks]
        results[name] = {k: round(float(np.mean([s[k] for s in scores])), 3) for k in ("exact", "root")}
    return results


def benchmark_separation(tracks, systems) -> dict:
    load = lambda p: librosa.load(p, sr=44100)[0]
    results = {}
    for name, system in {"mixture (no separation)": None, **systems}.items():
        scores = {s: [] for s in audio.STEMS}
        for track in tracks:
            with tempfile.TemporaryDirectory() as tmp:
                out = system(track / "mixture.wav", Path(tmp)) if system else None
                for stem in audio.STEMS:
                    estimate = load(out[stem] if out else track / "mixture.wav")
                    scores[stem].append(si_sdr(estimate, load(track / f"{stem}.wav")))
        results[name] = {s: round(float(np.median(v)), 2) for s, v in scores.items()}
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["chords", "separation"])
    p.add_argument("--data", required=True, help="use tracks that were NOT used for training")
    p.add_argument("--checkpoint")
    p.add_argument("--demucs", action="store_true")
    a = p.parse_args()
    tracks = sorted(t for t in Path(a.data).iterdir() if (t / "mixture.wav").is_file())
    if not tracks:
        raise SystemExit(f"No track folders in {a.data}")
    if a.task == "chords":
        systems = {"template baseline": audio.transcribe_chords}
        if a.checkpoint:
            systems["transformer"] = partial(chords_with_transformer, checkpoint=a.checkpoint)
        results = benchmark_chords(tracks, systems)
    else:
        systems = {"demucs": audio.separate_stems} if a.demucs else {}
        if a.checkpoint:
            systems["unet"] = partial(separate_with_unet, checkpoint=a.checkpoint)
        results = benchmark_separation(tracks, systems)
    print(json.dumps({"tracks": len(tracks), "results": results}, indent=2))


if __name__ == "__main__":
    main()
