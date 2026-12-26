from pathlib import Path

import pretty_midi

from .audio import PITCHES, QUALITIES


def export_midi(analysis: dict, out_path: Path) -> list[str]:
    """Write chords (block voicings) and, if present, transcribed notes as separate tracks."""
    midi = pretty_midi.PrettyMIDI(initial_tempo=analysis.get("tempo_bpm") or 120.0)
    tracks = []
    chords = [c for c in analysis.get("chords") or [] if c["label"] != "N"]
    if chords:
        inst = pretty_midi.Instrument(program=0, name="chords")
        for c in chords:
            root, quality = c["label"].split(":")
            base = 48 + PITCHES.index(root)
            inst.notes += [pretty_midi.Note(80, base + i, c["start"], c["end"]) for i in QUALITIES[quality]]
        midi.instruments.append(inst)
        tracks.append("chords")
    if analysis.get("notes"):
        inst = pretty_midi.Instrument(program=0, name="notes")
        inst.notes = [pretty_midi.Note(max(1, min(127, int(n["amplitude"] * 127))), n["pitch"],
                                       n["start"], n["end"]) for n in analysis["notes"]]
        midi.instruments.append(inst)
        tracks.append("notes")
    if not tracks:
        raise ValueError("Nothing to export: transcribe chords or notes first.")
    midi.write(str(out_path))
    return tracks
