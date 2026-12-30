import argparse
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import groupby
from pathlib import Path

import numpy as np
from pypinyin import Style, lazy_pinyin
import soundfile as sf
from scipy.signal import resample_poly
import soulxsinger
from third_party.yue2.abc_tools import parse_abc

from .prosody import dictionary, pronunciations, stresses
from .score import Song, read_json, save_json


SAMPLE_RATE = 24000
PHONES = Path(soulxsinger.__file__).parent / "utils/phoneme/phone_set.json"
PRONUNCIATIONS = {
    "woah": "W OW1", "mm": "M", "smudges": "S M AH1 JH IH0 Z", "streetlights": "S T R IY1 T L AY2 T S",
    "bassline": "B EY1 S L AY2 N", "streetlamp": "S T R IY1 T L AE2 M P",
    "handprint": "HH AE1 N D P R IH2 N T", "creakin": "K R IY1 K IH0 N",
    "coughin": "K AO1 F IH0 N", "mailman's": "M EY1 L M AE2 N Z", "van's": "V AE1 N Z",
    "bluegill": "B L UW1 G IH2 L", "slants": "S L AE1 N T S", "creaks": "K R IY1 K S",
    "windowsills": "W IH1 N D OW0 S IH2 L Z", "heater's": "HH IY1 T ER0 Z",
}
PINYIN = {"bu2": "bu4", "shui2": "shei2", "shai3": "se4", "shi5": "shi2", "tou5": "tou2"}


@dataclass(frozen=True, slots=True)
class Note:
    start: float
    end: float
    pitch: int
    phone: str
    word: str
    bar: int
    section: int
    line: int


@lru_cache(maxsize=1)
def onsets():
    # 从 CMUdict 中取得实际出现过的音节起始辅音组合。
    values = {()}
    for variants in dictionary().values():
        for variant in variants:
            for i, ph in enumerate(variant):
                if ph[-1].isdigit():
                    values.add(tuple(variant[:i]))
                    break
    return values


@lru_cache(maxsize=16384)
def english(word):
    word = word.casefold().replace("’", "'")
    count = len(stresses(word))
    variants = [PRONUNCIATIONS[word].split()] if word in PRONUNCIATIONS else pronunciations(word)
    if count == 1 and word == "mm":
        return ("en_M",)
    for variant in variants:
        vowels = [i for i, ph in enumerate(variant) if ph[-1].isdigit()]
        if len(vowels) != count:
            continue
        boundaries = [0]
        for left, right in zip(vowels, vowels[1:]):
            boundaries.append(next(k for k in range(left + 1, right + 1)
                                   if tuple(variant[k:right]) in onsets()))
        boundaries.append(len(variant))
        return tuple("en_" + "-".join(variant[a:b]) for a, b in zip(boundaries, boundaries[1:]))
    raise ValueError(f"请为 {word} 提供包含 {count} 个音节的发音")


def line_phones(syllables):
    chars = "".join(w for w, _, _ in syllables if not w.isascii() and len(w) == 1)
    pinyin = iter(lazy_pinyin(chars, style=Style.TONE3, neutral_tone_with_five=True))
    for word, index, _ in syllables:
        if not word.isascii() and len(word) == 1:
            ph = next(pinyin)
            yield "zh_" + PINYIN.get(ph, ph).replace("v", "u:")
        else:
            yield english(word)[index]


def notes(root):
    score = parse_abc((root / "score.abc").read_text(encoding="utf8"))
    song = Song.load(root / "song.json")
    if score.bpm != song.bpm:
        raise ValueError(score.bpm)
    rows = read_json(root / "alignment.json")
    vocab = set(read_json(PHONES))
    sung = []
    for _, group in groupby(rows, lambda r: (r["section"], r["line"])):
        line = list(group)
        phones = iter(line_phones([s for r in line for s in r["syllables"]]))
        for row in line:
            for word, index, stress in row["syllables"]:
                phone = next(phones)
                tokens = ["en_" + p for p in phone[3:].split("-")] if phone.startswith("en_") else [phone]
                if not set(tokens).issubset(vocab):
                    raise ValueError((row["text"], word, phone))
                sung.append((phone, word, row))
    result = []
    for (start, pitch, length), (phone, word, row) in zip(score.voices["Vocal"].notes, sung, strict=True):
        if int(start // 4) + 1 != row["bar"] or length <= 0:
            raise ValueError((row, start, length))
        result.append(Note(float(start), float(start + length), pitch, phone, word,
                           row["bar"], row["section"], row["line"]))
    if not result or any(x.end > y.start for x, y in zip(result, result[1:])):
        raise ValueError(f"请检查人声旋律 {root}")
    return song, result


def timed(events, beats, shift=0):
    coords = np.arange(len(beats))
    def at(value):
        if not 0 <= value <= coords[-1]:
            raise ValueError((value, coords[-1]))
        return float(np.interp(value, coords, beats))
    return [replace(n, start=at(n.start), end=at(n.end), pitch=n.pitch + shift) for n in events]


def phrases(events, limit=23.8):
    # 在歌词行之间选择留有呼吸时间的断点，同时限制单次声学推理长度。
    for section, group in groupby(events, lambda n: n.section):
        items = list(group)
        while items:
            stop = len(items)
            if items[-1].end - items[0].start > limit:
                cuts = [(min(.7, b.start - a.end) + .04 * (a.end - items[0].start), i)
                        for i, (a, b) in enumerate(zip(items, items[1:]), 1)
                        if a.line != b.line and a.end - items[0].start <= limit]
                if not cuts:
                    raise ValueError(f"第 {section} 段歌词单行超过 {limit} 秒")
                stop = max(cuts)[1]
            yield items[:stop]
            items = items[stop:]


def sequence(group, start, end):
    fields = {"note_text": [], "phoneme": [], "duration": [], "note_pitch": [], "note_type": []}
    def add(text, phone, duration, pitch, kind):
        if duration <= 0:
            raise ValueError((text, duration))
        for key, value in zip(fields, (text, phone, f"{duration:.9f}", pitch, kind), strict=True):
            fields[key].append(str(value))
    t = start
    for n in group:
        if n.start - t > 1e-6:
            add("<SP>", "<SP>", n.start - t, 0, 1)
        add(n.word, n.phone, n.end - n.start, n.pitch, 2)
        t = n.end
    if end - t > 1e-6:
        add("<SP>", "<SP>", end - t, 0, 1)
    if abs(sum(map(float, fields["duration"])) - (end - start)) > 1e-5:
        raise ValueError("音符和休止符时长与乐句范围不一致")
    return {"time": [round(start * 1000, 4), round(end * 1000, 4)],
            **{key: " ".join(values) for key, values in fields.items()}}


def make_reference(root, out, bar, count, octave):
    song, score_notes = notes(root)
    take = read_json(root / "remix/mix.json")["name"]
    grid = read_json(root / f"{take}_grid.json")
    if grid["concert_shift"] != 0:
        raise ValueError(grid["concert_shift"])
    selected = [n for n in score_notes if bar <= n.bar < bar + count]
    events = timed(selected, grid["beats"], 12 * octave)
    start, end = events[0].start - .12, events[-1].end + .16
    if not 3 <= end - start <= 16 or start < 0:
        raise ValueError((start, end))
    source = root / f"{take}_stems/vocals.flac"
    raw, rate = sf.read(source, start=round(start * 48000), stop=round(end * 48000),
                        always_2d=True, dtype="float32")
    if rate != 48000:
        raise ValueError(rate)
    prompt = resample_poly(raw.mean(1), 1, 2)
    peak = abs(prompt).max()
    if peak < .02 or not np.isfinite(peak):
        raise ValueError(peak)
    out.mkdir(parents=True)
    sf.write(out / "reference.flac", prompt * (.8 / peak), SAMPLE_RATE, subtype="PCM_24")
    ref = sequence(events, start, end)
    ref.update({"source": source.as_posix(), "title": song.title, "first_bar": bar,
                "bar_count": count, "octave": octave})
    save_json(out / "reference.json", ref)
    print(out, ref["note_text"], round(end - start, 2), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--bar", required=True, type=int)
    p.add_argument("--bars", type=int, default=4)
    p.add_argument("--octave", type=int, default=0)
    args = p.parse_args()
    make_reference(args.root, args.out, args.bar, args.bars, args.octave)


if __name__ == "__main__":
    main()
