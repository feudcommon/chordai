import torch

from model import SeparationUNet
from transcription_model import TranscriptionModel

MODELS = {"separator": SeparationUNet, "transcriber": TranscriptionModel}


def save(path, kind, config, model, optimizer, epoch, val_loss):
    torch.save({"kind": kind, "config": config, "state": model.state_dict(),
                "optimizer": optimizer.state_dict(), "epoch": epoch, "val_loss": val_loss}, path)


def load(path, kind):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["kind"] != kind:
        raise ValueError(f"{path} is a {data['kind']} checkpoint, expected {kind}")
    model = MODELS[kind](**data["config"])
    model.load_state_dict(data["state"])
    return model, data


def device():
    return "cuda" if torch.cuda.is_available() else "cpu"
