import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time

import torch

from .longform import Text, generate_text, load_author, structure
from .lyrics import briefs, eligible_line
from .scenes import chinese
from .score import save_json


def topics(n, seed):
    en = list(briefs(n, seed, None, None, "English", start=3500))
    zh = chinese(n, seed)
    for i, (a, b) in enumerate(zip(en, zh, strict=True)):
        a.pop("index")
        a["prompt"] += " Make the bridge a short conversation between the two people in the scene."
        b["prompt"] += "副歌以对话开头，桥段写多年后再次回到原地的情景。"
        yield a
        yield b


def usable(text, request):
    lines = text.verse1 + text.prechorus + text.chorus + text.verse2 + text.bridge
    return (len(set(text.chorus)) >= 3 and len(set(text.verse1 + text.verse2)) >= 10 and
            all(eligible_line(line, request["language"]) for line in lines))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--models", default=Path("models"), type=Path)
    parser.add_argument("--pairs", default=320, type=int)
    parser.add_argument("--batch", default=64, type=int)
    parser.add_argument("--seed", default=7341, type=int)
    args = parser.parse_args()
    requests = list(topics(args.pairs, args.seed))
    args.out.mkdir(parents=True)
    save_json(args.out / "input.json", {"seed": args.seed, "batch": args.batch, "songs": requests})
    components = load_author(args.models)
    torch.manual_seed(args.seed)
    unique = set()
    started = time.perf_counter()
    with (args.out / "samples.jsonl").open("x", encoding="utf8") as f:
        for start in range(0, len(requests), args.batch):
            group = requests[start:start + args.batch]
            answers, done = generate_text(group, components)
            for i, (job, raw, finish) in enumerate(zip(group, answers, done, strict=True), 6000 + start):
                key = f"song_{i:05d}"
                text = Text.model_validate_json(raw) if finish else None
                accepted = False
                if finish and usable(text, job):
                    song = structure(text, job)
                    if song.lyrics not in unique:
                        save_json(args.out / "inputs" / (key + ".json"), asdict(song))
                        unique.add(song.lyrics)
                        accepted = True
                f.write(json.dumps({"id": key, "output": raw, "complete": finish,
                                    "accepted": accepted}, ensure_ascii=False) + "\n")
            f.flush()
            print(start + len(group), len(unique), round(time.perf_counter() - started, 2),
                  round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)
    if not unique:
        raise ValueError("没有可用的歌词")


if __name__ == "__main__":
    main()
