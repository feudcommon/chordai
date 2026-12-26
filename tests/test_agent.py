import json
from types import SimpleNamespace as NS

import numpy as np
import pretty_midi
import pytest
import soundfile as sf

from agent import audio
from agent.loop import REFUSAL, Agent
from agent.retrieval.embedding_base import EmbeddingProvider
from agent.retrieval.keyword import tokenize
from agent.retrieval.reranker_base import Reranker
from agent.session import SongSession
from agent.theory import roman_numeral
from agent.tools import Toolbox


class FakeEmbedder(EmbeddingProvider):
    dimension = 64

    def _vec(self, text):
        v = np.zeros(64)
        for t in tokenize(text):
            v[sum(map(ord, t)) % 64] += 1
        return (v / max(np.linalg.norm(v), 1e-9)).tolist()

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class OverlapReranker(Reranker):
    def score(self, query, passages):
        q = set(tokenize(query))
        return [len(q & set(tokenize(p))) / max(len(q), 1) for p in passages]


def synth(path, chords, seconds=2.0):
    parts = []
    for midis in chords:
        t = np.arange(int(audio.SR * seconds)) / audio.SR
        tone = sum(np.sin(2 * np.pi * pretty_midi.note_number_to_hz(m) * h * t) / h
                   for m in midis for h in (1, 2))
        parts.append(tone * np.minimum(1, np.minimum(t, seconds - t) * 50) * 0.15)
    sf.write(path, np.concatenate(parts), audio.SR)
    return path


# C  G  Am  F  C  G  C
SONG = [(48, 60, 64, 67), (43, 59, 62, 67), (45, 60, 64, 69), (41, 60, 65, 69),
        (48, 60, 64, 67), (43, 59, 62, 67), (48, 60, 64, 67)]


@pytest.fixture
def session(tmp_path):
    return SongSession(synth(tmp_path / "song.wav", SONG), tmp_path / "out")


@pytest.fixture
def toolbox(session):
    return Toolbox(session, FakeEmbedder(), OverlapReranker(), threshold=0.5)


def label_at(chords, t):
    return next(c["label"] for c in chords if c["start"] <= t < c["end"])


def test_chords_key_and_romans(session):
    result = session.roman_numeral_analysis()
    chords = session.data["chords"]
    assert [label_at(chords, 2 * i + 1) for i in range(7)] == [
        "C:maj", "G:maj", "A:min", "F:maj", "C:maj", "G:maj", "C:maj"]
    assert (result["key"]["tonic"], result["key"]["mode"]) == ("C", "major")
    assert [roman_numeral(x, "C", "major") for x in ("C:maj", "G:maj", "A:min", "F:maj", "G:7")] == [
        "I", "V", "vi", "IV", "V7"]


def test_silence(tmp_path):
    path = tmp_path / "quiet.wav"
    sf.write(path, np.zeros(audio.SR), audio.SR)
    assert audio.transcribe_chords(path)["chords"] == []


def test_midi_and_json_persist(session, tmp_path):
    out = session.export_midi()
    assert out["tracks"] == ["chords"]
    assert pretty_midi.PrettyMIDI(out["midi_path"]).instruments[0].notes
    saved = json.loads(session.json_path.read_text())
    assert saved["midi_path"] == out["midi_path"]
    assert SongSession(session.audio_path, tmp_path / "out").data["chords"] == saved["chords"]


def test_stems_invalidate_full_mix_results(session):
    def fake_separate(path, out_dir):
        out_dir.mkdir(parents=True, exist_ok=True)
        return {s: str(synth(out_dir / f"{s}.wav", SONG)) for s in audio.STEMS}

    session.backends["separate"] = fake_separate
    assert session.transcribe_chords()["chord_source"] == "full mix"
    session.separate_stems()
    assert session.data["chords"] is None
    assert session.transcribe_chords()["chord_source"] == "bass+other stems"


def test_demucs_failure_is_reported(toolbox, monkeypatch):
    monkeypatch.setattr(audio.subprocess, "run", lambda *a, **k: NS(returncode=1, stderr="no weights"))
    result = toolbox.call("separate_stems", {})
    assert not result["ok"] and "no weights" in result["error"]


def test_tools_reject_paths_and_unknown_names(toolbox):
    assert not toolbox.call("transcribe_chords", {"path": "/etc/passwd"})["ok"]
    assert not toolbox.call("_save", {})["ok"]


def test_dual_rag_and_gate(toolbox):
    toolbox.call("roman_numeral_analysis", {})
    assert "V to I" in toolbox.call("search_music_theory", {"query": "authentic cadence"})["passages"][0]
    assert toolbox.call("search_song_context", {"query": "tempo estimated key"})["ok"]
    assert not toolbox.call("search_music_theory", {"query": "sourdough hydration ratio"})["ok"]


def scripted(*turns):
    replies = iter(turns)

    def create(**_):
        turn = next(replies)
        calls = None
        if isinstance(turn, tuple):
            calls = [NS(id="1", function=NS(name=turn[0], arguments=turn[1]))]
        message = NS(content=None if calls else turn, tool_calls=calls)
        return NS(choices=[NS(message=message)])

    return NS(chat=NS(completions=NS(create=create)))


def test_agent_answers_from_tools(toolbox):
    agent = Agent(toolbox, scripted(("transcribe_chords", "{}"), "It starts on C."), "fake")
    assert agent.ask("first chord?") == "It starts on C."
    assert agent.trace == [("transcribe_chords", True)]


@pytest.mark.parametrize("turns", [
    ("It is in F#.",),
    (("search_music_theory", '{"query": "sourdough"}'), "Use 75% water."),
    (("transcribe_chords", "not json"), "It is in F#."),
])
def test_agent_refuses_without_evidence(toolbox, turns):
    assert Agent(toolbox, scripted(*turns), "fake").ask("?") == REFUSAL


def test_step_limit(toolbox):
    agent = Agent(toolbox, scripted(*[("transcribe_chords", "{}")] * 2), "fake", max_steps=2)
    assert "limit" in agent.ask("loop")
