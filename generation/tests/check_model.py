import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bach.material import synthetic_song
from bach.patches import serialize, WIDTH, MUSIC
from bach.train import load_weights


@torch.inference_mode()
def check(model):
    song, slots, bars = synthetic_song(160340)
    xt, ct, train = serialize(song, slots, bars, False).arrays()
    device = model.patch.weight.device
    prev = torch.tensor(xt[:-1], device=device, dtype=torch.long)[None]
    ctrl = torch.tensor(ct[1:], device=device, dtype=torch.long)[None]
    states = model.encode(prev, ctrl)
    for stop in (14, 48, prev.shape[1] - 1):
        memory = []
        prefix = model.encode(prev[:, :stop], ctrl[:, :stop], collect=memory)
        next_h = model.encode(prev[:, stop:stop + 1], ctrl[:, stop:stop + 1], past=memory)
        torch.testing.assert_close(prefix, states[:, :stop], atol=.0002, rtol=.0002)
        torch.testing.assert_close(next_h, states[:, stop:stop + 1], atol=.0004, rtol=.0004)
    targets = torch.tensor(xt[1:], device=device, dtype=torch.long)
    select = (ctrl[0, :, 0] == MUSIC).nonzero().flatten()[:24]
    x = targets[select]
    y = x.roll(1, 0)
    h = states[0, select]
    v, a = model.decoder(h, x)
    projected = model.decoder.prepare_stream(h)
    previous = x.new_full((len(x), 2), 256)
    past = None
    states_by_step = []
    for t in range(WIDTH):
        current, past = model.decoder.step(projected, previous, t, past)
        states_by_step.append(current)
        previous = x[:, :, t]
    torch.testing.assert_close(torch.stack(states_by_step, dim=1), model.decoder.states(h, x),
                               atol=.0003, rtol=.0003)
    for t in (0, 3, 8, WIDTH - 1):
        other = x.clone()
        other[:, :, t:] = y[:, :, t:]
        v2, a2 = model.decoder(h, other)
        torch.testing.assert_close(a[:, :t + 1], a2[:, :t + 1])
        torch.testing.assert_close(v[:, :t], v2[:, :t])
        other[:, 1, t] = x[:, 1, t]
        v3, a3 = model.decoder(h, other)
        torch.testing.assert_close(v[:, :t + 1], v3[:, :t + 1])
    print("已验证上下文缓存、声部条件概率和因果掩码", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = p.parse_args()
    check(load_weights(args.checkpoint, args.device).eval())
