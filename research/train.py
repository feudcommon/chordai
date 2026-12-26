"""
python -m research.train separator   --data DIR --out sep.pt
python -m research.train transcriber --data DIR --out chords.pt
DIR/<track>/ holds mixture.wav + drums/bass/other/vocals.wav (separator, MUSDB18-HQ layout)
or mixture.wav + chords.lab (transcriber).
"""
import argparse
import random
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

import Preprocessing as pre
from agent.audio import STEMS
from model import apply_complex_mask

from . import tokens
from .checkpoint import MODELS, device, load, save
from .infer import SEGMENT
from .labels import frame_labels, read_lab


class Separation:
    def __init__(self, tracks):
        self.tracks = tracks

    def sample(self, rng):
        track = rng.choice(self.tracks)
        total = sf.info(track / "mixture.wav").frames
        start = rng.randrange(max(1, total - SEGMENT))
        specs = []
        for name in ("mixture", *STEMS):
            wav, sr = sf.read(track / f"{name}.wav", start=start, frames=SEGMENT, dtype="float32",
                              always_2d=True)
            if sr != 44100:
                raise ValueError(f"{track}: expected 44.1 kHz audio")
            wav = np.pad(wav.T, ((0, 0), (0, SEGMENT - len(wav))))
            if len(wav) == 1:
                wav = np.repeat(wav, 2, axis=0)
            specs.append(np.stack([librosa.stft(c, n_fft=2048, hop_length=512) for c in wav]))
        return specs[0], np.stack(specs[1:])

    def loss(self, model, batch, dev):
        mix = torch.from_numpy(np.stack([m for m, _ in batch])).to(dev)
        target = torch.from_numpy(np.stack([s for _, s in batch])).to(dev)
        x = torch.cat([mix.real, mix.imag], dim=1)
        estimate = apply_complex_mask(*model(x), mix)
        return (estimate - target).abs().mean()


class Transcription:
    def __init__(self, tracks):
        self.items = []
        for track in tracks:
            cqt = pre.compute_cqt(track / "mixture.wav").astype(np.float32)
            labels = frame_labels(read_lab(track / "chords.lab"), cqt.shape[1], tokens.FRAME_S)
            self.items.append((cqt, labels))

    def sample(self, rng):
        cqt, labels = rng.choice(self.items)
        start = rng.randrange(max(1, cqt.shape[1] - tokens.CHUNK))
        chunk = cqt[:, start:start + tokens.CHUNK]
        part = labels[start:start + tokens.CHUNK]
        pad = tokens.CHUNK - chunk.shape[1]
        return np.pad(chunk, ((0, 0), (0, pad))), tokens.encode(part + ["N"] * pad)

    def loss(self, model, batch, dev):
        cqt = torch.from_numpy(np.stack([c for c, _ in batch])).to(dev)
        width = max(len(t) for _, t in batch)
        ids = torch.tensor([t + [tokens.PAD] * (width - len(t)) for _, t in batch], device=dev)
        logits = model(cqt, ids[:, :-1])
        return torch.nn.functional.cross_entropy(
            logits.flatten(0, 1), ids[:, 1:].flatten(), ignore_index=tokens.PAD)


def train(kind, data, out, config, epochs=50, steps=200, batch_size=4, lr=3e-4, seed=0, resume=False):
    random.seed(seed)
    torch.manual_seed(seed)
    tracks = sorted(p for p in Path(data).iterdir() if (p / "mixture.wav").is_file())
    if len(tracks) < 2:
        raise SystemExit(f"Need at least 2 track folders in {data}")
    random.Random(seed).shuffle(tracks)  # split by track, so no song is in both sets
    held = max(1, len(tracks) // 10)
    task = Separation if kind == "separator" else Transcription
    train_set, val_set = task(tracks[held:]), task(tracks[:held])
    rng = random.Random(seed + 1)
    val_batches = [[val_set.sample(random.Random(i * 100 + j)) for j in range(batch_size)] for i in range(4)]

    dev = device()
    start, best = 0, float("inf")
    if resume and Path(out).is_file():
        model, state = load(out, kind)
        config, start, best = state["config"], state["epoch"] + 1, state["val_loss"]
    else:
        model, state = MODELS[kind](**config), None
    model.to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    if state:
        optimizer.load_state_dict(state["optimizer"])

    history = []
    for epoch in range(start, epochs):
        model.train()
        total = 0.0
        for _ in range(steps):
            loss = train_set.loss(model, [train_set.sample(rng) for _ in range(batch_size)], dev)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()
        model.eval()
        with torch.no_grad():
            val = sum(val_set.loss(model, b, dev).item() for b in val_batches) / len(val_batches)
        history.append((total / steps, val))
        print(f"epoch {epoch}  train {total / steps:.4f}  val {val:.4f}", flush=True)
        if val < best:  # only the best weights are kept
            best = val
            save(out, kind, config, model, optimizer, epoch, val)
    return history


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=list(MODELS))
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--small", action="store_true", help="tiny model for a CPU smoke run")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.kind == "separator":
        config = {"base_ch": 8 if a.small else 32}
    else:
        config = {"vocab_size": tokens.VOCAB}
        if a.small:
            config.update(embed_dim=64, num_heads=4, ffn_dim=128, enc_layers=2, dec_layers=2)
    train(a.kind, a.data, a.out, config, a.epochs, a.steps, a.batch_size, a.lr, resume=a.resume)


if __name__ == "__main__":
    main()
