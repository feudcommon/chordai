"""One song = one folder with an analysis.json that every tool reads and updates."""
import hashlib
import json
from pathlib import Path

from . import audio, midi, theory

SCHEMA_VERSION = 1


class SongSession:
    def __init__(self, audio_path: str | Path, out_root: str | Path = "output", backends=None):
        self.audio_path = Path(audio_path).resolve()
        if not self.audio_path.is_file():
            raise FileNotFoundError(f"No such audio file: {self.audio_path}")
        digest = hashlib.sha256(self.audio_path.read_bytes()).hexdigest()
        self.dir = Path(out_root) / f"{self.audio_path.stem}-{digest[:8]}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.json_path = self.dir / "analysis.json"
        # swap in your own models here, e.g. {"separate": my_unet_separate}
        self.backends = {"separate": audio.separate_stems, "chords": audio.transcribe_chords,
                         "notes": audio.transcribe_notes, **(backends or {})}
        if self.json_path.is_file():
            self.data = json.loads(self.json_path.read_text())
        else:
            self.data = {"schema_version": SCHEMA_VERSION, "file": self.audio_path.name,
                         "sha256": digest, "duration_s": None, "tempo_bpm": None,
                         "time_signature": None, "key": None, "stems": None, "chords": None,
                         "notes": None, "midi_path": None, "chord_source": None}

    def _save(self):
        self.json_path.write_text(json.dumps(self.data, indent=2))

    def separate_stems(self) -> dict:
        if not self.data["stems"] or not all(Path(p).is_file() for p in self.data["stems"].values()):
            self.data["stems"] = self.backends["separate"](self.audio_path, self.dir / "stems")
            # anything computed from the full mix is now stale
            self.data.update(chords=None, key=None, notes=None, midi_path=None, chord_source=None)
            self._save()
        return {"stems": self.data["stems"]}

    def _pitched_source(self) -> tuple[Path, str]:
        if self.data["stems"]:
            return audio.harmonic_mix(self.data["stems"], self.dir / "harmonic.wav"), "bass+other stems"
        return self.audio_path, "full mix"

    def transcribe_chords(self) -> dict:
        if self.data["chords"] is None:
            path, source = self._pitched_source()
            result = self.backends["chords"](path)
            chroma = result.pop("chroma_mean")
            self.data.update(result, chord_source=source, key=theory.estimate_key(chroma))
            self._save()
        return {k: self.data[k] for k in ("key", "tempo_bpm", "duration_s", "chord_source", "chords")}

    def transcribe_notes(self) -> dict:
        if self.data["notes"] is None:
            path, _ = self._pitched_source()
            self.data["notes"] = self.backends["notes"](path)
            self._save()
        notes = self.data["notes"]
        return {"note_count": len(notes), "first_notes": notes[:40]}

    def roman_numeral_analysis(self) -> dict:
        self.transcribe_chords()
        key = self.data["key"]
        if not key["tonic"]:
            raise ValueError("No key could be estimated (silent or unpitched audio).")
        for chord in self.data["chords"]:
            chord["roman"] = theory.roman_numeral(chord["label"], key["tonic"], key["mode"])
        self._save()
        return {"key": key, "progression": [
            {k: c[k] for k in ("start", "end", "label", "roman")} for c in self.data["chords"]]}

    def export_midi(self) -> dict:
        if self.data["chords"] is None and self.data["notes"] is None:
            self.transcribe_chords()
        path = self.dir / "song.mid"
        tracks = midi.export_midi(self.data, path)
        self.data["midi_path"] = str(path)
        self._save()
        return {"midi_path": str(path), "tracks": tracks}
