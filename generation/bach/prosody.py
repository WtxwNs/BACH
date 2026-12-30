from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re

import cmudict

from .score import Song


WORD = re.compile(r"[a-zA-Z]+(?:['’][a-zA-Z]+)*|[\u3400-\u9fff]|[0-9]+")
WEAK = frozenset("a an the of to at in on and or but if that as for it my your his her their is are".split())
LEXICON = {
    "ooh": (1,), "oh": (1,), "la": (1,), "mm": (1,), "woah": (1,),
    "yeah": (1,), "fire": (1,), "hour": (1,), "every": (1, 0),
    "our": (1,), "memory": (1, 0, 0), "radio": (1, 0, 0),
    "smudges": (1, 0), "streetlights": (1, 1), "bassline": (1, 1), "streetlamp": (1, 1),
    "handprint": (1, 1), "creakin": (1, 0), "coughin": (1, 0), "mailman's": (1, 0),
    "van's": (1,), "bluegill": (1, 1), "slants": (1,), "windowsills": (1, 0, 1),
    "creaks": (1,), "heater's": (1, 0),
}


@lru_cache(maxsize=1)
def dictionary():
    return cmudict.dict()


@lru_cache(maxsize=1)
def graphemes():
    import nltk

    root = Path("models/nltk_data").resolve()
    for path in ("corpora/cmudict.zip", "taggers/averaged_perceptron_tagger.zip"):
        if not (root / path).is_file():
            raise FileNotFoundError(root / path)
    nltk.data.path.insert(0, str(root))
    for path in ("corpora/cmudict.zip", "taggers/averaged_perceptron_tagger.zip"):
        if Path(str(nltk.data.find(path))).resolve() != (root / path):
            raise ValueError(path)
    from g2p_en import G2p

    return G2p()


@lru_cache(maxsize=65536)
def pronunciations(token):
    if token in dictionary():
        return dictionary()[token]
    if not re.fullmatch(r"[a-z]+(?:'[a-z]+)*", token):
        raise ValueError(f"请将歌词中的数字或符号写成发音 {token!r}")
    phones = graphemes().predict(token)
    if not phones or any(p.startswith("<") for p in phones):
        raise ValueError(f"无法预测发音 {token!r}")
    return (phones,)


@lru_cache(maxsize=65536)
def stresses(token):
    token = token.lower().replace("’", "'")
    if "\u3400" <= token[0] <= "\u9fff":
        return (1,)
    if token in WEAK:
        return (0,)
    if token in LEXICON:
        return LEXICON[token]
    result = tuple(int(ph[-1] != "0") for ph in pronunciations(token)[0] if ph[-1].isdigit())
    if not result:
        raise ValueError(f"缺少元音 {token!r}")
    return result


def syllables(line):
    words = WORD.findall(line)
    return tuple((word, i, s) for word in words for i, s in enumerate(stresses(word)))


@lru_cache(maxsize=1)
def mandarin_words():
    import jieba

    segmenter = jieba.Tokenizer()
    directory = Path(".work").resolve()
    directory.mkdir(exist_ok=True)
    segmenter.tmp_dir = str(directory)
    segmenter.initialize()
    return segmenter


@lru_cache(maxsize=4096)
def connected(line):
    # 标记需要连续演唱的相邻音节，位置 i 表示第 i 个音节与前一个音节相连。
    entries = syllables(line)
    joins = {i for i, (_, j, _) in enumerate(entries) if j > 0}
    if entries and all("\u3400" <= w[0] <= "\u9fff" for w, _, _ in entries):
        text = "".join(w for w, _, _ in entries)
        start = 0
        for word in mandarin_words().cut(text):
            joins.update(range(start + 1, start + len(word)))
            start += len(word)
        if start != len(entries):
            raise ValueError(text)
        joins.update(i for i, w in enumerate(text) if i and w in "的着了得吧吗呢啊呀")
    return frozenset(joins)


def divide(line, n, word_phrasing=False):
    # 优先在单词之间换小节，用动态规划兼顾各个小节的音节密度。
    entries = syllables(line)
    joins = connected(line) if word_phrasing else ()
    total = len(entries)
    if 0 < total < n:
        # 极短的应答先留出器乐小节，再将每个音节放入一个小节。
        return ((),) * (n - total) + tuple((item,) for item in entries)
    if not n <= total <= 8 * n:
        raise ValueError(f"歌词的音节数量与小节数量不匹配 {total}/{n} {line!r}")
    paths = {0: (0.0, ())}
    for _ in range(n):
        options = {}
        for left, (cost, splits) in paths.items():
            for right in range(left + 1, min(left + 8, total) + 1):
                count = right - left
                score = cost + (count - total / n) ** 2 + 0.24 * (1 - entries[left][2])
                if right < total and entries[right][1] != 0:
                    score += 2.4
                if right in joins:
                    score += 4.0
                if right == total and n > 1:
                    score += count * 0.48
                if right not in options or score < options[right][0]:
                    options[right] = (score, splits + (entries[left:right],))
        paths = options
    return paths[total][1]


@dataclass(frozen=True, slots=True)
class Slot:
    section: int
    index: int
    count: int
    stress: int
    line: int
    final: bool
    joins: int = 0
    continuing: bool = False


def schedule(song: Song):
    slots, mapping = [], []
    for si, section in enumerate(song.sections):
        n = section.length - section.tail
        if not section.lines:
            slots.extend(Slot(si, i, 0, 0, -1, i % 2 == 1) for i in range(n))
            continue
        if n < len(section.lines):
            raise ValueError(f"{section.label} 需要为每行歌词至少分配一个小节")
        index = 0
        for j, line in enumerate(section.lines):
            k = round((j + 1) * n / len(section.lines)) - index
            pieces = divide(line, k, song.word_phrasing)
            joins = connected(line) if song.word_phrasing else ()
            passed = 0
            for pos, chunk in enumerate(pieces):
                if not chunk:
                    slots.append(Slot(si, index, 0, 0, -1, index % 2 == 1))
                    index += 1
                    continue
                stress = sum(s << i for i, (_, _, s) in enumerate(chunk))
                link = sum(1 << i for i in range(len(chunk)) if passed + i in joins)
                slot = Slot(si, index, len(chunk), stress, j, pos == len(pieces) - 1, link, passed > 0)
                passed += len(chunk)
                mapping.append({"bar": len(slots) + 1, "section": si + 1, "line": j + 1,
                                "text": line, "syllables": chunk})
                slots.append(slot)
                index += 1
        slots.extend(Slot(si, i, 0, 0, -1, i % 2 == 1) for i in range(index, section.length))
    return slots, mapping
