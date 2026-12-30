from dataclasses import dataclass
import numpy as np

from .score import GENRES, SECTIONS, Bar, Song


WIDTH = 16
PAD, NOOP, BOS, START, SOA, EOA, END, EOD = range(8)
MUSIC = 8
TEXT = 9
CTRL_SIZES = (10, len(GENRES) + 1, 24, 3, len(SECTIONS) + 1, 33, 33, 10, 257, 4, 9, 33)
MAX_PATCHES = 8
PITCHES = tuple(p for p in range(36, 97) if p % 12 in (0, 2, 4, 5, 7, 9, 11))


def one(value):
    return bytes([value]) + bytes(WIDTH - 1)


EMPTY = one(NOOP)


def pieces(data):
    return [data[i:i + WIDTH].ljust(WIDTH, b"\0") for i in range(0, len(data), WIDTH)]


def pairs(bar: Bar):
    v, a = (pieces(text.encode("ascii")) for text in bar.streams())
    n = max(len(v), len(a))
    if not 1 <= n <= MAX_PATCHES:
        raise ValueError(n)
    return list(zip(v + [EMPTY] * (n - len(v)), a + [EMPTY] * (n - len(a)), strict=True))


def join_pairs(stream):
    if not stream:
        raise ValueError("乐谱片段为空")
    return tuple(b"".join(p[k].rstrip(b"\0") for p in stream if p[k] != EMPTY).decode("ascii")
                 for k in (0, 1))


def features(song, slot, fragment=0):
    sec = song.sections[slot.section]
    return (MUSIC, GENRES.index(song.genre) + 1, song.bpm // 10, int(song.minor) + 1,
            SECTIONS.index(sec.label) + 1, min(32, slot.index + 1), min(32, sec.length - slot.index),
            slot.count + 1, slot.stress + 1, int(slot.final) + 1, fragment + 1,
            min(32, slot.section + 1))


def tag(kind):
    return (kind,) + (0,) * (len(CTRL_SIZES) - 1)


def open_control(control, advance=False):
    # 段落长度未知。结束标记与继续演奏下一小节使用完全相同的条件。
    values = list(map(int, control))
    if values[0] != MUSIC:
        raise ValueError(control)
    values[6] = 0
    if advance:
        values[5] = min(32, values[5] + 1)
        values[7] = values[8] = values[10] = 1
    if values[7] == 1:
        values[9] = 1 + (values[5] - 1) % 2
    return tuple(values)


@dataclass
class Trace:
    tokens: list
    ctrl: list
    targets: list
    open_form: bool = False

    @classmethod
    def new(cls, song: Song, condition=True, open_form=False):
        seq = cls([], [], [], open_form)
        seq.mark(BOS)
        seq.text("Compose paired ABC measures.\n[Tags]\n" + song.style + "\n[Lyrics]\n")
        if condition:
            seq.text("\n".join(line for s in song.sections for line in s.lines))
        return seq

    def mark(self, value, target=False):
        self.tokens.append((one(value), one(value)))
        self.ctrl.append(tag(SOA if target else value))
        self.targets.append(int(target))

    def text(self, text):
        for chunk in pieces(text.encode("utf8")):
            self.tokens.append((chunk, EMPTY))
            self.ctrl.append(tag(TEXT))
            self.targets.append(0)

    def start(self, section, condition=True):
        self.mark(START)
        self.text(section.text if condition else f"[{section.label}]")
        self.mark(SOA)

    def control(self, song, slot, fragment=0):
        ctrl = features(song, slot, fragment)
        return open_control(ctrl) if self.open_form else ctrl

    def add(self, song, slot, bar):
        for j, pair in enumerate(pairs(bar)):
            self.tokens.append(pair)
            self.ctrl.append(self.control(song, slot, j))
            self.targets.append(1)

    def end(self):
        self.mark(EOA, target=True)
        if self.open_form:
            self.ctrl[-1] = open_control(self.ctrl[-2], advance=True)
        self.mark(END)

    def arrays(self):
        values = np.frombuffer(b"".join(v + a for v, a in self.tokens), dtype=np.uint8)
        return values.reshape(-1, 2, WIDTH), np.asarray(self.ctrl, np.int16), np.asarray(self.targets, np.uint8)

    def report(self):
        return [{"vocal": v.hex(), "accompaniment": a.hex(), "control": c, "target": bool(t)}
                for (v, a), c, t in zip(self.tokens, self.ctrl, self.targets, strict=True)]


def serialize(song, slots, bars, condition=True, open_form=False):
    if not len(slots) == len(bars) == song.length:
        raise ValueError((len(slots), len(bars), song.length))
    trace = Trace.new(song, condition, open_form)
    offset = 0
    for si, sec in enumerate(song.sections):
        trace.start(sec, condition)
        for i in range(sec.length):
            slot = slots[offset]
            if (slot.section, slot.index) != (si, i):
                raise ValueError(slot)
            trace.add(song, slot, bars[offset])
            offset += 1
        trace.end()
    trace.mark(EOD)
    return trace
