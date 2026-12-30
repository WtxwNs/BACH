import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from difflib import SequenceMatcher
from functools import lru_cache
import json
from pathlib import Path
from statistics import median

import numpy as np

from third_party.yue2.abc_tools import AbcError, KEYS, parse_abc
from .data import pack, save_shard
from .patches import PITCHES
from .prosody import Slot, syllables
from .score import Bar, Song, CHORDS, TONES, TONICS, TONIC_SHIFT, SECTIONS, chord_name, save_json, score_abc


LABELS = {name: name for name in SECTIONS}
LABELS.update({"prechorus": "pre-chorus", "pre chorus": "pre-chorus", "postchorus": "post-chorus",
               "instrumental": "interlude", "solo": "interlude", "ending": "outro"})


@lru_cache(maxsize=16)
def dictionary(tonic):
    symbols = {chord_name(i, tonic): i for i in range(len(CHORDS))}
    for chord, code in list(symbols.items()):
        for bass in ("A", "B", "C", "D", "E", "F", "G", "Ab", "Bb", "Db", "Eb", "Gb",
                     "A#", "C#", "D#", "F#", "G#"):
            symbols[chord + "/" + bass] = code
    return symbols


def concert_key(key):
    # 将引导谱统一到 C 大调或 a 小调的级数，保留相对音程。
    return next(k for k in TONICS if (KEYS[k] - KEYS[key]) % 12 == 0)


@lru_cache(maxsize=128)
def diatonic(pitch):
    return min(PITCHES, key=lambda p: abs(pitch - p))


def align_notes(notes, n, shift):
    by_bar = [[] for _ in range(n)]
    if not notes:
        return by_bar
    med = median(p for _, p, _ in notes)
    shift += round((med - shift - 67) / 12) * 12
    for start, p, length in notes:
        onset = min(n * 16 - 1, round(start * 4))
        i, tick = divmod(onset, 16)
        stop = min(16, max(tick + 1, round((start + length) * 4) - i * 16))
        row = by_bar[i]
        if row and row[-1][0] == tick:
            if row[-1][2] >= stop - tick:
                continue
            row.pop()
        if row and row[-1][0] + row[-1][2] > tick:
            t, old, _ = row[-1]
            row[-1] = (t, old, tick - t)
        row.append((tick, diatonic(p - shift), stop - tick))
    return by_bar


def bar_chords(voice, n, tonic, vocals, instruments):
    lookup = dictionary(tonic)
    budgets = [Counter() for _ in range(n)]
    chords = voice.chords
    for i, (time, symbol) in enumerate(chords):
        if symbol not in lookup:
            continue
        end = chords[i + 1][0] if i + 1 < len(chords) else voice.time
        while time < end:
            bar = int(time // 4)
            boundary = min(end, 4 * (bar + 1))
            budgets[bar][lookup[symbol]] += boundary - time
            time = boundary
    if sum(bool(row) for row in budgets) < .72 * n:
        return []
    result = []
    for i, row in enumerate(budgets):
        if row:
            result.append(row.most_common(1)[0][0])
        else:
            # 无标注的小节根据持续时间最长的和弦内音确定和弦。
            notes = vocals[i] + instruments[i]
            score = [sum(d for _, p, d in notes if p % 12 in tones) for tones in TONES[:6]]
            result.append(int(np.argmax(score)))
    return result


def normalize(parsed, spec):
    voice = parsed.voices["Vocal"]
    n = len(voice.bars)
    if not 24 <= n <= 176 or not 40 <= parsed.bpm <= 220:
        return "length"
    if any(length != 4 for _, length, _ in voice.bars):
        return "meter"
    if len(set(k for _, k in voice.keys)) != 1:
        return "key_changes"
    tonic = concert_key(voice.key)
    shift = TONIC_SHIFT[TONICS.index(tonic)]
    vocals = align_notes(voice.notes, n, shift)
    ins = align_notes(parsed.voices["Ins"].notes, n, shift)
    harmony = bar_chords(voice, n, tonic, vocals, ins)
    if not harmony:
        return "harmony"
    sections = [(k, LABELS.get(label.lower(), "unknown")) for k, label in parsed.sections]
    expected = [s.label for s in spec.sections]
    observed = [label for _, label in sections]
    pairs = SequenceMatcher(None, expected, observed, autojunk=False).get_matching_blocks()
    mapping = {b + j: a + j for a, b, size in pairs for j in range(size)}
    kept, slots, bars = [], [], []
    for seg, ref in mapping.items():
        part = spec.sections[ref]
        start = sections[seg][0]
        end = sections[seg + 1][0] if seg + 1 < len(sections) else n
        count = end - start
        if not 1 <= count <= 32:
            continue
        per_bar = [len(row) for row in vocals[start:end]]
        if max(per_bar) > 8:
            continue
        stresses = [s for line in part.lines for _, _, s in syllables(line)]
        n_notes = sum(per_bar)
        if stresses and not .55 * len(stresses) <= n_notes <= 1.8 * len(stresses):
            continue
        if not stresses and n_notes:
            continue
        consumed = 0
        index = len(kept)
        kept.append(replace(part, bars=count))
        for j, qty in enumerate(per_bar):
            stress = sum(stresses[((consumed + k) * len(stresses)) // n_notes] << k
                         for k in range(qty))
            i = start + j
            number = consumed * len(part.lines) // max(1, n_notes)
            consumed += qty
            slots.append(Slot(index, j, qty, stress, number, j % 2 == 1 or j == count - 1))
            bars.append(Bar(tuple(vocals[i]), tuple(ins[i]), harmony[i]))
    if sum(bool(s.lines) for s in kept) < 2 or len(bars) < 16:
        return "structure"
    song = replace(spec, bpm=parsed.bpm, minor=voice.key.endswith("m"), tonic=tonic, sections=tuple(kept))
    score_abc(song, bars)
    return song, slots, bars


def process(spec, text):
    parsed = parse_abc(text)
    return normalize(parsed, spec)


def load_records(inputs, teachers, workers):
    result = []
    seen = set()
    counts = Counter()
    with ProcessPoolExecutor(workers) as pool:
        jobs = []
        for source in teachers:
            for line in (source / "scores.jsonl").read_text(encoding="utf8").splitlines():
                row = json.loads(line)
                key = row["id"]
                if key in seen:
                    raise ValueError(key)
                seen.add(key)
                if row["truncated"]:
                    counts["truncated"] += 1
                    continue
                song = Song.load(inputs / f"{key}.json")
                jobs.append((key, pool.submit(process, song, row["abc"])))
        for key, future in jobs:
            # 仅拒绝第三方 ABC 校验器判为非法的模型输出，其余异常直接终止。
            if isinstance(future.exception(), AbcError):
                counts["invalid_abc"] += 1
                continue
            record = future.result()
            if isinstance(record, str):
                counts[record] += 1
            else:
                counts["accepted"] += 1
                result.append((key, record))
    return result, counts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--teachers", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=7341)
    args = p.parse_args()
    records, counts = load_records(args.inputs, args.teachers, args.workers)
    print(dict(counts), flush=True)
    if len(records) < 8:
        raise ValueError("有效乐谱数量不足")
    args.out.mkdir(parents=True)
    rng = np.random.default_rng(args.seed)
    rng.shuffle(records)
    nval = max(4, round(.1 * len(records)))
    metadata = {"counts": dict(counts), "songs": {}}
    for split, group in (("valid", records[:nval]), ("train", records[nval:])):
        packed = []
        for key, (spec, slots, bars) in group:
            packed.append(pack(spec, slots, bars))
            metadata["songs"][key] = {"split": split, "bars": len(bars), "bpm": spec.bpm,
                                      "key": spec.key, "labels": [s.label for s in spec.sections]}
        print(split, save_shard(args.out / f"{split}_000.npz", packed))
    save_json(args.out / "index.json", metadata)


if __name__ == "__main__":
    main()
