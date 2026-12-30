import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from bach.patches import EOA, MUSIC, pairs, serialize
from bach.prosody import schedule
from bach.score import Bar, Song, read_json, save_json
from bach.train import load_weights


def logits(model, song, slots, bars, condition, open_form=False):
    tokens, controls, _ = serialize(song, slots, bars, condition, open_form).arrays()
    device = model.patch.weight.device
    seq = torch.tensor(tokens, dtype=torch.long, device=device)
    attrs = torch.as_tensor(controls, dtype=torch.long, device=device)
    mask = (attrs[1:, 0] == MUSIC) & (seq[1:, 0, 0] != EOA)
    labels = seq[1:][mask]
    h = model.encode(seq[None, :-1], attrs[None, 1:])[0, mask]
    voice, accompaniment = model.decoder(h, labels)
    return torch.stack([voice, accompaniment], dim=1).float(), labels


@torch.inference_mode()
def verify(root, model):
    # 对整首乐谱做一次教师强制计算，独立核对逐字符自回归采样时记录的联合概率。
    song = Song.load(root / "song.json")
    bars = [Bar.from_dict(x) for x in read_json(root / "bars.json")]
    run = read_json(root / "generation.json")
    guidance = run["settings"]["guidance"]
    slots, _ = schedule(song)
    open_form = run["settings"].get("open_form", False)
    predictions, labels = logits(model, song, slots, bars, True, open_form)
    if guidance != 1:
        base, other = logits(model, song, slots, bars, False, open_form)
        torch.testing.assert_close(other, labels)
        predictions = base + guidance * (predictions - base)
    valid = F.pad(labels[:, :, :-1].ne(0), (1, 0), value=True)
    lp = predictions.log_softmax(-1).gather(-1, labels[..., None]).squeeze(-1)
    likelihood = (lp * valid).sum((1, 2)).cpu().numpy()
    counts = valid.sum((1, 2)).cpu().numpy()
    start = 0
    samples = []
    for i, (bar, row) in enumerate(zip(bars, run["bars"], strict=True)):
        end = start + len(pairs(bar))
        if "reprise_from" in row:
            if row["reprise_from"] > i or bar != bars[row["reprise_from"] - 1]:
                raise ValueError((root, i))
        else:
            predicted = float(likelihood[start:end].sum())
            events = int(counts[start:end].sum())
            error = abs(predicted - row["joint_logp"]) / events
            if not np.isfinite(error) or error > .06:
                raise ValueError((root, i + 1, predicted, row["joint_logp"], error))
            samples.append({"bar": i + 1, "characters": events, "logp": row["joint_logp"],
                            "teacher_logp": predicted, "error_per_character": error})
        start = end
    if start != len(likelihood) or not samples:
        raise ValueError(root)
    max_error = max(r["error_per_character"] for r in samples)
    overall = sum(abs(r["logp"] - r["teacher_logp"]) for r in samples) / sum(r["characters"] for r in samples)
    result = {"root": root.as_posix(), "checkpoint": run["checkpoint"], "bars": len(bars),
              "predicted_bars": len(samples), "reprises": len(bars) - len(samples),
              "mean_abs_error_per_character": overall, "max_bar_error_per_character": max_error,
              "patches": len(likelihood), "measurements": samples}
    print(root, len(samples), len(bars), round(overall, 6), round(max_error, 6), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roots", type=Path, nargs="+")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    groups = {}
    for root in args.roots:
        path = Path(read_json(root / "generation.json")["checkpoint"].replace("\\", "/"))
        groups.setdefault(path, []).append(root)
    results = []
    for checkpoint, roots in groups.items():
        dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
        model = load_weights(checkpoint, args.device, dtype=dtype).eval()
        results.extend(verify(r, model) for r in roots)
        del model
    save_json(args.out, results)


if __name__ == "__main__":
    main()
