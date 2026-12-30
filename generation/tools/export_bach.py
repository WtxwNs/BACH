import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from safetensors.torch import save_file
import torch

from bach.score import save_json
from bach.train import load_weights


STAGES = (
    ("phrases", "phrases/model/epoch_04.pt", "model.safetensors"),
    ("multilingual", "multilingual/epoch_03.pt", "stages/multilingual.safetensors"),
    ("duet", "duet/epoch_04.pt", "stages/duet.safetensors"),
    ("lyrics", "lyrics_fit/epoch_08.pt", "stages/lyrics.safetensors"),
    ("pretrain-02", "pretrain/epoch_02.pt", "stages/pretrain-02.safetensors"),
    ("pretrain-01", "pretrain/epoch_01.pt", "stages/pretrain-01.safetensors"),
)


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def export(source, destination, stage):
    original = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    config = original["config"]
    destination.parent.mkdir(exist_ok=True, parents=True)
    if destination.exists():
        raise FileExistsError(destination)
    metadata = {"format": "pt", "stage": stage, "bach_config": json.dumps(config, sort_keys=True)}
    save_file(original["weights"], destination, metadata=metadata)
    model = load_weights(destination, device="cpu", dtype=torch.bfloat16)
    state = model.state_dict()
    if asdict(model.cfg) != config or state.keys() != original["weights"].keys():
        raise ValueError(destination)
    for key, tensor in original["weights"].items():
        if tensor.dtype != state[key].dtype or not torch.equal(tensor, state[key]):
            raise ValueError((destination, key))
    count = sum(p.numel() for p in model.parameters())
    receipt = {"stage": stage, "parameters": count, "tensors": len(state),
               "bytes": destination.stat().st_size, "sha256": digest(destination),
               "epoch": original["training"]["epoch"], "step": original["training"]["step"]}
    print(destination, receipt, flush=True)
    return config, receipt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    torch.set_num_threads(min(6, torch.get_num_threads()))
    report = {}
    settings = None
    for stage, source, filename in STAGES:
        config, report[filename] = export(args.runs / source, args.out / filename, stage)
        if settings is None:
            settings = config
            save_json(args.out / "config.json", config)
        elif config != settings:
            raise ValueError(stage)
    save_json(args.out / "checkpoints.json", report)


if __name__ == "__main__":
    main()
