import argparse
from pathlib import Path

import torch

from bach.compose import section_boundary
from bach.patches import Trace
from bach.prosody import schedule
from bach.score import Song, Bar, read_json
from bach.train import load_weights


@torch.inference_mode()
def check(root, checkpoint, device):
    song = Song.load(root / "song.json")
    slots, _ = schedule(song)
    bars = [Bar.from_dict(b) for b in read_json(root / "bars.json")]
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    torch.set_num_threads(min(8, torch.get_num_threads()))
    model = load_weights(checkpoint, device, dtype).eval()
    traces = [Trace.new(song), Trace.new(song, False)]
    offset = 0
    for sec in song.sections:
        for branch, trace in enumerate(traces):
            trace.start(sec, branch == 0)
            for index in range(offset, offset + sec.length):
                trace.add(song, slots[index], bars[index])
        offset += sec.length
        scores = section_boundary(model, traces, 1.2)
        print(sec.label, offset, scores, flush=True)
        for trace in traces:
            trace.end()
    if offset != len(bars):
        raise ValueError(offset)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("song", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    check(args.song, args.checkpoint, args.device)
