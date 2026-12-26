# ChordAI

Music analysis: stem separation, chord/key/note transcription, roman numeral analysis, MIDI export,
and a tool-calling LLM layer over two retrievers (this song, and music theory notes).

## Run (Python 3.11)

    pip install -r requirements.txt
    python -m agent.cli analyze song.wav --stems --notes
    export CHORDAI_LLM_API_KEY=... CHORDAI_LLM_MODEL=...   # any OpenAI-compatible API with tool calling
    export CHORDAI_LLM_BASE_URL=...                        # optional, e.g. http://localhost:11434/v1
    python -m agent.cli chat song.wav
    python -m pytest

## What is in the live path

| Step | Backend |
|---|---|
| Stems | Demucs `htdemucs` (pretrained) |
| Notes | Basic Pitch (pretrained) |
| Chords, tempo | librosa chroma templates, beat sync, Viterbi smoothing |
| Key | Krumhansl-Kessler profiles |
| Roman numerals | music21 |
| Retrieval | BM25 + BGE-small, RRF, cross-encoder, confidence gate (vendored from rag-helpdesk-agent) |

## Research track (custom models)

`model.py` (complex-mask U-Net) and `transcription_model.py` (encoder-decoder Transformer) train from
scratch and emit the same JSON as the baselines.

    # one folder per track: mixture.wav + drums/bass/other/vocals.wav (MUSDB18-HQ layout)
    python -m research.train separator --data musdb18hq/train --out sep.pt --resume
    # one folder per track: mixture.wav + chords.lab  ("start end label" per line)
    python -m research.train transcriber --data chords/train --out chords.pt --resume

    python -m research.benchmark separation --data musdb18hq/test --checkpoint sep.pt --demucs
    python -m research.benchmark chords --data chords/test --checkpoint chords.pt
    python -m agent.cli analyze song.wav --separator sep.pt --chord-model chords.pt

Full-size training needs a GPU. `--small` gives a tiny model to check the code on a CPU.
`--resume` continues from the best saved epoch.

### Synthetic sanity check (says nothing about real music)

Small Transformer (96-dim, 2+2 layers), 60 synthetic training songs, 30 epochs of 50 steps,
exact chord accuracy on 8 unseen synthetic songs:

| System | Exact |
|---|---|
| Template baseline | 0.99 |
| Transformer, RoPE only | 0.54 |
| Transformer, RoPE + sinusoidal encoder positions (current) | 0.78 |

One seed. No checkpoint has been trained on real recordings.

## Limits

- Chord vocabulary: maj, min, 7, maj7, min7, N. No inversions; one key per song.
- Time signature is not estimated.
- The agent refuses when no tool returned evidence. It does not check each sentence against that evidence.
- The 0.2 gate threshold is inherited from the Helpdesk and has not been tuned for these documents.
- Accuracy has not been benchmarked on real recordings.
