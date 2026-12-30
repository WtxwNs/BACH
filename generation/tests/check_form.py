import argparse
from dataclasses import replace
import math
from pathlib import Path

import torch

from bach.compose import LETTERS
from bach.form import endings
from bach.patches import EOA, MUSIC, WIDTH, serialize
from bach.prosody import schedule
from bach.score import Bar, Song, read_json, save_json
from bach.train import load_weights


def forward(model, song, slots, bars, condition):
    sequence, control, _ = serialize(song, slots, bars, condition, open_form=True).arrays()
    device = model.patch.weight.device
    tok = torch.tensor(sequence, dtype=torch.long, device=device)
    attrs = torch.as_tensor(control, dtype=torch.long, device=device)
    rows = (attrs[1:, 0] == MUSIC) & (attrs[1:, 10] == 1)
    if attrs[1:][rows][:, 6].any():
        raise ValueError("存在可见的剩余小节数量")
    h = model.encode(tok[None, :-1], attrs[None, 1:])[0, rows]
    empty = torch.zeros(len(h), 2, WIDTH, dtype=torch.long, device=device)
    decoder = model.decoder
    state = decoder.states(h, empty)[:, 0]
    a = decoder.a_head(state)
    stop = decoder.v_head(state + decoder.current_a.weight[EOA])
    play = decoder.v_head(state + decoder.current_a.weight[ord('"')])
    return torch.stack((a, stop, play)).float()


def predict(model, song, bars, scale):
    slots, _ = schedule(song)
    positive = forward(model, song, slots, bars, True)
    if scale != 1:
        negative = forward(model, song, slots, bars, False)
        positive = negative + scale * (positive - negative)
    a, stop, play = positive.log_softmax(-1)
    eos = a[:, EOA] + stop[:, EOA]
    music = a[:, ord('"')] + play[:, ord("z")]
    sung = a[:, ord('"')] + play[:, [*LETTERS, ord("z")]].amax(-1)
    return torch.stack((eos, music, sung), dim=-1).tolist()


@torch.inference_mode()
def check(model, root):
    song = Song.load(root / "song.json")
    slots, _ = schedule(song)
    bars = [Bar.from_dict(b) for b in read_json(root / "bars.json")]
    log = read_json(root / "generation.json")
    if not log["settings"]["open_form"]:
        raise ValueError(root)
    scale = log["settings"]["guidance"]
    predictions = predict(model, song, bars, scale)
    errors, decisions = [], []
    i = t = 0
    for no, part in enumerate(song.sections):
        sung = part.length - part.tail if part.lines else 0
        options = endings(sung)
        record = log["bars"][i + part.length - 1]["boundary"]
        candidates = record["choices"]
        explored = [Bar.from_dict(b) for b in record["lookahead"]]
        if any(b.vocal for b in explored) or len(explored) + part.length != candidates[-1]["bars"]:
            raise ValueError((no, candidates))
        trial = predictions
        if explored:
            longer = list(song.sections)
            if part.lines:
                longer[no] = replace(part, tail=part.tail + len(explored))
            else:
                longer[no] = replace(part, bars=part.length + len(explored))
            end = i + part.length
            trial = predict(model, replace(song, sections=tuple(longer)), bars[:end] + explored + bars[end:], scale)
        previous = 0.
        for k, row in enumerate(candidates):
            j = row["bars"]
            if j != list(options)[k] or row["penalty"] != options[j]:
                raise ValueError((no, j))
            logp = torch.tensor([row["end_logp"], row["continue_logp"]], dtype=torch.float64).log_softmax(0)
            if abs(previous + logp[0].item() + options[j] - row["rank"]) > 1.e-6:
                raise ValueError(row)
            previous += logp[1].item()
            if not math.isclose(previous, row["prefix"], abs_tol=1.e-7):
                raise ValueError(row)
            predicted = trial[t + j]
            errors.extend((abs(predicted[0] - row["end_logp"]), abs(predicted[1] - row["continue_logp"])))
        selected = max(candidates, key=lambda x: x["rank"])
        if selected["bars"] != part.length or selected["end_logp"] != record["end_logp"]:
            raise ValueError(selected)
        if any(previous + options[j] > selected["rank"] for j in list(options)[len(candidates):]):
            raise ValueError("尚有未比较的候选长度")
        decisions.append({"section": no + 1, "bars": part.length, "choices": candidates})
        for j in range(part.length + 1):
            ended = j == part.length
            vocal = not ended and slots[i].count > 0
            eligible = j in options
            row = log["bars"][i - 1]["boundary"] if ended else log["bars"][i]["before"]
            if not ended and eligible != row["can_end"]:
                raise ValueError((no, j, row))
            predicted = predictions[t]
            errors.extend([abs(row["end_logp"] - predicted[0]),
                           abs(row["continue_logp"] - predicted[2 if vocal else 1])])
            if not ended:
                i += 1
            t += 1
    if i != len(bars) or t != len(predictions) or max(errors) > 1.0:
        raise ValueError((i, t, len(predictions), max(errors)))
    print(song.title, len(decisions), len(song.sections), round(max(errors), 5), flush=True)
    return {"root": root.as_posix(), "checked": t, "sections": len(song.sections),
            "max_logp_error": max(errors), "choices": decisions}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roots", type=Path, nargs="+")
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    checkpoint, = {Path(read_json(r / "generation.json")["checkpoint"].replace("\\", "/"))
                   for r in args.roots}
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    model = load_weights(checkpoint, args.device, dtype).eval()
    save_json(args.out, [check(model, root) for root in args.roots])


if __name__ == "__main__":
    main()
