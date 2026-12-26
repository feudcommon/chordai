"""Key estimation and roman numeral analysis."""
import numpy as np
from music21 import chord as m21chord
from music21 import key as m21key
from music21 import roman

from .audio import PITCHES, QUALITIES

# Krumhansl-Kessler key profiles
MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def estimate_key(chroma_mean: list[float]) -> dict:
    chroma = np.asarray(chroma_mean, dtype=float)
    if chroma.std() < 1e-9:
        return {"tonic": None, "mode": None, "margin": 0.0}
    ranked = sorted(
        ((float(np.corrcoef(chroma, np.roll(profile, i))[0, 1]), i, mode)
         for mode, profile in (("major", MAJOR), ("minor", MINOR)) for i in range(12)),
        reverse=True,
    )
    (best, index, mode), second = ranked[0], ranked[1]
    # a small margin means the key is ambiguous (often relative major/minor)
    return {"tonic": PITCHES[index], "mode": mode, "margin": round(best - second[0], 3)}


def _m21_name(name: str) -> str:
    return name.replace("b", "-")


def roman_numeral(label: str, tonic: str, mode: str) -> str | None:
    if label == "N":
        return None
    root_name, quality = label.split(":")
    root = PITCHES.index(root_name)
    pitches = [f"{_m21_name(PITCHES[(root + i) % 12])}{3 + (root + i) // 12}" for i in QUALITIES[quality]]
    key = m21key.Key(_m21_name(tonic), mode)
    return roman.romanNumeralFromChord(m21chord.Chord(pitches), key).figure
