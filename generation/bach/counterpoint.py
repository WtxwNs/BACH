import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import random

import numpy as np

from .data import pack, save_shard
from .distill import load_records
from .material import synthetic_song
from .score import Bar, MAJOR, ROOTS, TONES, read_json, save_json, score_abc


def answer_patterns(genre, final):
    if final:
        return (
            ((12, 4),), ((10, 2), (12, 4)), ((10, 2), (12, 2), (14, 2)),
            ((8, 4), (12, 2), (14, 2)), ((8, 4), (12, 4)), ((12, 2), (14, 2)),
            ((8, 8),), ((6, 2), (8, 4), (12, 4)), ((8, 3), (12, 2), (14, 2)),
        )
    if genre in ("soul", "funk", "electronic", "pop"):
        return (
            ((2, 2), (6, 2), (10, 2), (14, 2)), ((2, 2), (6, 2), (12, 2)),
            ((0, 4), (6, 2), (10, 2)), ((0, 6), (8, 4)), ((0, 8), (8, 8)),
            ((0, 12),), ((4, 4), (10, 2), (12, 4)), ((6, 2), (10, 2), (14, 2)),
        )
    return (
        ((0, 8), (8, 8)), ((0, 12),), ((0, 4), (4, 4), (8, 4), (12, 4)),
        ((0, 6), (6, 2), (8, 8)), ((0, 16),), ((0, 8), (8, 4), (12, 4)),
        ((4, 4), (8, 8)), ((2, 4), (8, 4), (12, 4)),
    )


@lru_cache(maxsize=512)
def tones(chord, previous, reference, above):
    center = 73 if above else 62
    options, weights = [], []
    for p in range(60, 80):
        if p % 12 not in MAJOR:
            continue
        delta = abs(p - reference)
        fit = (2.4 if p % 12 in TONES[chord] else -1.4) + .5 * (p % 12 == ROOTS[chord])
        fit -= 2.0 * (delta % 12 in (1, 6, 11)) + 2.1 * (delta == 0)
        fit += 1.05 * (delta % 12 in (3, 4, 8, 9)) + .55 * (delta % 12 in (5, 7))
        fit -= .048 * (p - center) ** 2 + .19 * abs(p - previous) + 1.1 * (p == previous)
        options.append(p)
        weights.append(fit)
    return options, np.exp(weights).tolist()


def answer(bar, timing, past, above, rng):
    line = []
    last = past if past is not None else (74 if above else 62)
    for start, duration in timing:
        ref = min(bar.vocal, key=lambda e: max(0, e[0] - start, start + 1 - e[0] - e[2]))[1]
        pitches, prob = tones(bar.chord, last, ref, above)
        last = rng.choices(pitches, prob, k=1)[0]
        line.append((start, last, duration))
    return Bar(bar.vocal, tuple(line), bar.chord)


def enrich(spec, slots, bars, rng):
    # 训练器乐应答时保留原谱已有的声部与段落，复现相同段落中的器乐动机。
    arranged = []
    patterns = {}
    repeats = {}
    above = rng.random() < .66
    last = None
    for slot, bar in zip(slots, bars, strict=True):
        part = spec.sections[slot.section]
        key = (part.label, slot.index, bar)
        if key in repeats:
            bar = repeats[key]
        elif bar.vocal and not bar.instrumental:
            strong = part.label in ("chorus", "post-chorus", "bridge")
            rate = (.82 if strong else .68) if slot.final else (.58 if strong else .26)
            if rng.random() < rate:
                k = (part.label, slot.index % 4, slot.final)
                if k not in patterns or rng.random() < .21:
                    patterns[k] = rng.choice(answer_patterns(spec.genre, slot.final))
                bar = answer(bar, patterns[k], last, above, rng)
        repeats[key] = bar
        last = bar.instrumental[-1][1] if bar.instrumental else None
        arranged.append(bar)
    return arranged


def exercise(index):
    spec, slots, bars = synthetic_song(1500000 + index)
    arr = enrich(spec, slots, bars, random.Random(99001 + index))
    if index % 128 == 0:
        score_abc(spec, arr)
    return pack(spec, slots, arr, condition=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, default=Path("runs/words-b"))
    p.add_argument("--teachers", nargs="+", type=Path,
                   default=[Path("runs/teacher-a"), Path("runs/teacher-b")])
    p.add_argument("--split", type=Path, default=Path("runs/conditioned/index.json"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--studies", type=int, default=2048)
    p.add_argument("--workers", type=int, default=12)
    args = p.parse_args()
    records, counts = load_records(args.inputs, args.teachers, args.workers)
    splits = read_json(args.split)["songs"]
    if set(splits) != {k for k, _ in records}:
        raise ValueError("训练与验证歌曲清单不一致")
    args.out.mkdir(parents=True)
    meta = {"source": str(args.split), "studies": args.studies, "counts": dict(counts)}
    for subset in ("train", "valid"):
        data = []
        duets, measures = 0, 0
        for k, (spec, slots, bars) in records:
            if splits[k]["split"] != subset:
                continue
            enriched = enrich(spec, slots, bars, random.Random(k))
            duets += sum(bool(b.vocal and b.instrumental) for b in enriched)
            measures += len(enriched)
            if subset == "train":
                data.append(pack(spec, slots, bars))
            data.append(pack(spec, slots, enriched))
            score_abc(spec, enriched)
        print(subset, len(data), duets, measures, flush=True)
        meta[subset] = {"simultaneous": duets, "measures": measures}
        if subset == "train":
            with ProcessPoolExecutor(args.workers) as pool:
                data.extend(pool.map(exercise, range(args.studies), chunksize=32))
        meta[subset]["packed"] = save_shard(args.out / (subset + "_000.npz"), data)
    save_json(args.out / "index.json", meta)
    print(meta, flush=True)


if __name__ == "__main__":
    main()
