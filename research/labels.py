"""Read .lab chord annotations (start end label, Harte notation)."""
from pathlib import Path

from agent.audio import PITCHES

NOTE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def simplify(label: str) -> str:
    """Map a Harte label onto the model's vocabulary (inversions and extensions are dropped)."""
    label = label.split("/")[0]
    if label in ("N", "X", ""):
        return "N"
    root, _, quality = label.partition(":")
    pitch = (NOTE[root[0]] + root.count("#") - root[1:].count("b")) % 12
    quality = quality.split("(")[0] or "maj"
    for prefix, name in (("maj7", "maj7"), ("maj9", "maj7"), ("min7", "min7"), ("min9", "min7"),
                         ("min", "min"), ("maj", "maj"), ("7", "7"), ("9", "7"), ("11", "7"), ("13", "7")):
        if quality.startswith(prefix):
            return f"{PITCHES[pitch]}:{name}"
    return "N"  # dim, aug, sus and others are outside the vocabulary


def read_lab(path: Path) -> list[tuple[float, float, str]]:
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            start, end, label = line.split()[:3]
            rows.append((float(start), float(end), simplify(label)))
    return rows


def frame_labels(rows, n_frames: int, frame_s: float) -> list[str]:
    labels = ["N"] * n_frames
    for start, end, label in rows:
        for i in range(max(0, round(start / frame_s)), min(n_frames, round(end / frame_s))):
            labels[i] = label
    return labels
