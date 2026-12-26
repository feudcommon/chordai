"""Run the custom models with the same signatures as the baselines, so they swap in directly."""
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

import Preprocessing as pre
from agent import audio
from model import apply_complex_mask

from . import tokens
from .checkpoint import device, load

SEGMENT = 512 * 255  # samples at 44.1 kHz -> 256 STFT frames (about 3 s)


def separate_with_unet(audio_path: Path, out_dir: Path, checkpoint: str) -> dict[str, str]:
    dev = device()
    model = load(checkpoint, "separator")[0].to(dev).eval()
    y, sr = librosa.load(audio_path, sr=44100, mono=False)
    if y.ndim == 1:
        y = np.stack([y, y])
    length, hop = y.shape[1], SEGMENT // 2
    padded = np.pad(y, ((0, 0), (hop, SEGMENT)))  # so every real sample gets two windows
    out = np.zeros((len(audio.STEMS), 2, padded.shape[1]), dtype=np.float32)
    weight = np.zeros(padded.shape[1], dtype=np.float32)
    window = np.hanning(SEGMENT + 2)[1:-1].astype(np.float32)
    for start in range(0, length + hop, hop):
        piece = padded[:, start:start + SEGMENT]
        spec = np.stack([librosa.stft(c, n_fft=2048, hop_length=512) for c in piece])
        x = torch.from_numpy(pre.complex_to_model_input(spec))[None].to(dev)
        with torch.no_grad():
            real, imag = model(x)
            stems = apply_complex_mask(real, imag, pre.numpy_stft_to_torch_complex(spec)[None].to(dev))
        for i, stem in enumerate(stems[0].cpu().numpy()):
            wav = pre.reconstruct_waveform(stem)
            n = min(wav.shape[1], SEGMENT)
            out[i, :, start:start + n] += wav[:, :n] * window[:n]
        weight[start:start + SEGMENT] += window
    out = (out / np.maximum(weight, 1e-8))[:, :, hop:hop + length]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, wav in zip(audio.STEMS, out):
        paths[name] = str(out_dir / f"{name}.wav")
        sf.write(paths[name], wav.T, sr, subtype="FLOAT")
    return paths


def chords_with_transformer(audio_path: Path, checkpoint: str) -> dict:
    dev = device()
    model = load(checkpoint, "transcriber")[0].to(dev).eval()
    y, sr = librosa.load(audio_path, sr=22050)
    duration = len(y) / sr
    if not np.any(y):
        return {"chords": [], "tempo_bpm": None, "duration_s": round(duration, 2), "chroma_mean": [0.0] * 12}
    cqt = pre.compute_cqt(audio_path).astype(np.float32)
    chords = []
    for offset in range(0, cqt.shape[1], tokens.CHUNK):
        chunk = cqt[:, offset:offset + tokens.CHUNK]
        valid = chunk.shape[1]
        chunk = np.pad(chunk, ((0, 0), (0, tokens.CHUNK - valid)))
        ids = model.generate(torch.from_numpy(chunk)[None].to(dev), tokens.BOS, tokens.EOS,
                             max_len=tokens.MAX_LEN)[0].tolist()
        position = 0
        for label, frames in tokens.decode(ids[1:]):
            end = min(position + frames, valid)
            if end <= position:
                break
            start_s = round((offset + position) * tokens.FRAME_S, 2)
            end_s = round(min((offset + end) * tokens.FRAME_S, duration), 2)
            if chords and chords[-1]["label"] == label and abs(chords[-1]["end"] - start_s) < 0.02:
                chords[-1]["end"] = end_s
            elif end_s > start_s:
                chords.append({"start": start_s, "end": end_s, "label": label})
            position = end
    tempo = float(np.atleast_1d(librosa.beat.beat_track(y=y, sr=sr)[0])[0])
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    return {"chords": chords, "tempo_bpm": round(tempo, 1) if tempo else None,
            "duration_s": round(duration, 2), "chroma_mean": chroma.mean(axis=1).round(4).tolist()}
