import json
from functools import partial

import numpy as np
import soundfile as sf

from agent import audio
from agent.session import SongSession
from research import tokens
from research.benchmark import benchmark_chords, chord_scores, si_sdr
from research.infer import chords_with_transformer, separate_with_unet
from research.labels import read_lab, simplify
from research.synth import make_dataset
from research.train import train

SMALL = {"vocab_size": tokens.VOCAB, "embed_dim": 32, "num_heads": 4, "ffn_dim": 64,
         "enc_layers": 1, "dec_layers": 1}


def test_tokens_round_trip():
    labels = ["C:maj"] * 256 + ["A:min"] * 256
    assert tokens.decode(tokens.encode(labels)[1:]) == [("C:maj", 256), ("A:min", 256)]


def test_label_mapping():
    assert [simplify(x) for x in ("Db", "A:min/b3", "G:9", "Cb:maj7", "B:dim", "X")] == [
        "C#:maj", "A:min", "G:7", "B:maj7", "N", "N"]


def test_metrics():
    x = np.random.default_rng(0).standard_normal(1000)
    assert si_sdr(x * 0.5, x) > 60
    assert chord_scores([{"start": 0, "end": 1, "label": "C:maj"}],
                        [(0, 1, "C:min")]) == {"exact": 0.0, "root": 1.0}


def test_both_stages_train_and_emit_json(tmp_path):
    data = make_dataset(tmp_path / "data", 3, bars=7)
    sep, chords = tmp_path / "sep.pt", tmp_path / "chords.pt"
    train("separator", data, sep, {"base_ch": 4}, epochs=2, steps=4, batch_size=2, lr=3e-3)
    history = train("transcriber", data, chords, SMALL, epochs=3, steps=8, batch_size=2, lr=3e-3)
    assert history[-1][0] < history[0][0]

    song = data / "song000" / "mixture.wav"
    stems = separate_with_unet(song, tmp_path / "stems", str(sep))
    assert sf.info(stems["bass"]).frames == sf.info(song).frames

    session = SongSession(song, tmp_path / "out", {
        "separate": partial(separate_with_unet, checkpoint=str(sep)),
        "chords": partial(chords_with_transformer, checkpoint=str(chords))})
    session.separate_stems()
    session.transcribe_chords()
    record = json.loads(session.json_path.read_text())
    assert set(record["stems"]) == set(audio.STEMS) and isinstance(record["chords"], list)


def test_benchmark_runs_on_labelled_tracks(tmp_path):
    data = make_dataset(tmp_path / "d", 2, bars=4)
    tracks = sorted(data.iterdir())
    result = benchmark_chords(tracks, {"baseline": audio.transcribe_chords})
    assert read_lab(tracks[0] / "chords.lab") and 0 <= result["baseline"]["exact"] <= 1
