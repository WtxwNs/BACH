from dataclasses import asdict, dataclass
from fractions import Fraction
from functools import lru_cache
import json
from pathlib import Path

from third_party.yue2.abc_tools import KEYS, key_accidentals, parse_abc


GENRES = ("pop", "rock", "folk", "soul", "electronic", "ballad", "country", "funk")
SECTIONS = ("intro", "verse", "pre-chorus", "chorus", "interlude", "bridge", "outro", "post-chorus")
INSTRUMENTAL = ("intro", "interlude", "outro")
TONICS = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
TONIC_SHIFT = (0, 1, 2, 3, 4, 5, -6, -5, -4, -3, -2, -1)
MAJOR = (0, 2, 4, 5, 7, 9, 11)
NAMES = "CDEFGAB"
CHORDS = (
    "C", "Dm", "Em", "F", "G", "Am", "Bdim",
    "Cmaj7", "Dm7", "Em7", "Fmaj7", "G7", "Am7", "Bm7b5",
    "Csus2", "Fsus2", "Gsus4", "Gsus2", "C6", "F6",
)
QUALITIES = {
    "": (0, 4, 7), "m": (0, 3, 7), "dim": (0, 3, 6), "7": (0, 4, 7, 10),
    "m7": (0, 3, 7, 10), "maj7": (0, 4, 7, 11), "m7b5": (0, 3, 6, 10),
    "sus2": (0, 2, 7), "sus4": (0, 5, 7), "6": (0, 4, 7, 9),
}
ROOTS = tuple(MAJOR[NAMES.index(name[0])] for name in CHORDS)
TONES = tuple(tuple((root + i) % 12 for i in QUALITIES[name[1:]])
              for root, name in zip(ROOTS, CHORDS, strict=True))
UNITS = (16, 12, 8, 6, 4, 3, 2, 1)
Event = tuple[int, int, int]
Events = tuple[Event, ...]


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf8")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


@dataclass(frozen=True, slots=True)
class Section:
    label: str
    lines: tuple[str, ...] = ()
    bars: int = 0
    tail: int = 0

    def __post_init__(self):
        if self.label not in SECTIONS:
            raise ValueError(self.label)
        if any(not s.strip() or "\n" in s for s in self.lines):
            raise ValueError(self.lines)
        if self.bars < 0 or (not self.lines and self.bars < 1):
            raise ValueError(f"请为纯器乐段指定小节数量 {self.label}")
        if self.tail < 0 or (not self.lines and self.tail):
            raise ValueError(f"器乐过渡只用于歌词结束的位置 {self.label}")

    @property
    def length(self):
        return (self.bars or 2 * len(self.lines)) + self.tail

    @property
    def text(self):
        return "\n".join([f"[{self.label.title()}]", *self.lines])


@dataclass(frozen=True, slots=True)
class Song:
    title: str
    style: str
    genre: str
    bpm: int
    tonic: str
    minor: bool
    sections: tuple[Section, ...]
    word_phrasing: bool = False

    def __post_init__(self):
        if not self.title or not self.style or not self.sections:
            raise ValueError("歌曲名称、风格和段落均不能为空")
        if self.genre not in GENRES or self.tonic not in TONICS:
            raise ValueError((self.genre, self.tonic))
        if not 40 <= self.bpm <= 220 or type(self.minor) is not bool or type(self.word_phrasing) is not bool:
            raise ValueError((self.bpm, self.minor))

    @property
    def lyrics(self):
        return "\n\n".join(section.text for section in self.sections)

    @property
    def shift(self):
        return TONIC_SHIFT[TONICS.index(self.tonic)]

    @property
    def key(self):
        if not self.minor:
            return self.tonic
        return next(key for key, fifths in KEYS.items() if key.endswith("m") and fifths == KEYS[self.tonic])

    @property
    def length(self):
        return sum(s.length for s in self.sections)

    @classmethod
    def from_dict(cls, d):
        sections = tuple(Section(s["label"], tuple(s.get("lines", ())), s.get("bars", 0), s.get("tail", 0))
                         for s in d["sections"])
        return cls(**{**d, "sections": sections})

    @classmethod
    def load(cls, path):
        return cls.from_dict(read_json(path))


def check_events(events: Events):
    end = 0
    for start, pitch, length in events:
        if not (end <= start < start + length <= 16) or pitch % 12 not in MAJOR:
            raise ValueError(events)
        if not 36 <= pitch <= 96:
            raise ValueError(pitch)
        end = start + length


@dataclass(frozen=True, slots=True)
class Bar:
    vocal: Events
    instrumental: Events
    chord: int

    def __post_init__(self):
        check_events(self.vocal)
        check_events(self.instrumental)
        if not 0 <= self.chord < len(CHORDS):
            raise ValueError(self.chord)

    @classmethod
    def from_dict(cls, d):
        return cls(tuple(map(tuple, d["vocal"])), tuple(map(tuple, d["instrumental"])), d["chord"])

    def streams(self):
        return (voice_text(self.vocal, "C") + "|",
                f'"{CHORDS[self.chord]}"' + voice_text(self.instrumental, "C") + "|")


@lru_cache(maxsize=None)
def letter(pitch, tonic):
    offset = TONIC_SHIFT[TONICS.index(tonic)]
    index = (MAJOR.index(pitch % 12) + NAMES.index(tonic[0])) % 7
    name = NAMES[index]
    written = pitch + offset - key_accidentals(tonic)[name]
    if written % 12 != MAJOR[index]:
        raise ValueError((pitch, tonic))
    register = written // 12 - 5
    return name + "," * -register if register <= 0 else name.lower() + "'" * (register - 1)


@lru_cache(maxsize=None)
def chord_name(index, tonic):
    name = CHORDS[index]
    root = letter(60 + ROOTS[index], tonic)[0].upper()
    accidental = {-1: "b", 0: "", 1: "#"}[key_accidentals(tonic)[root]]
    return root + accidental + name[1:]


@lru_cache(maxsize=None)
def duration_parts(length):
    parts = []
    while length:
        unit = next(n for n in UNITS if n <= length)
        parts.append(str(unit) if unit > 1 else "")
        length -= unit
    return tuple(parts)


@lru_cache(maxsize=None)
def duration_text(name, length):
    return ("" if name == "z" else "-").join(name + x for x in duration_parts(length))


def voice_text(events, tonic):
    pieces = []
    t = 0
    for onset, pitch, length in events:
        pieces.append(duration_text("z", onset - t))
        pieces.append(duration_text(letter(pitch, tonic), length))
        t = onset + length
    pieces.append(duration_text("z", 16 - t))
    return "".join(pieces)


def score_abc(song: Song, bars: list[Bar]):
    if len(bars) != song.length:
        raise ValueError((song.length, len(bars)))
    out = [
        "X:1", "T:", "M:4/4", "L:1/16", f"Q:1/4={song.bpm}",
        'V: Vocal clef=treble name="Vocal Melody" snm="Vocal"',
        'V: Ins clef=treble name="Ins Melody" snm="Inst."',
        f"K:{song.key}",
    ]
    base = 0
    for section in song.sections:
        out.append("% " + section.label)
        for start in range(base, base + section.length, 4):
            group = bars[start:min(start + 4, base + section.length)]
            # YuE2 规定和弦标记写在 Vocal 声部，模型内部由伴奏声部生成和弦。
            v = "".join(f'"{chord_name(b.chord, song.tonic)}"{voice_text(b.vocal, song.tonic)}|'
                        for b in group)
            a = ("Z" + (str(len(group)) if len(group) != 1 else "") + "|"
                 if all(not b.instrumental for b in group)
                 else "".join((voice_text(b.instrumental, song.tonic) if b.instrumental else "Z")
                              + "|" for b in group))
            out.extend(["V: Vocal", v, "V: Ins", a])
        base += section.length
    text = "\n".join(out) + "\n"
    verify_abc(song, bars, text)
    return text


def verify_abc(song, bars, text):
    parsed = parse_abc(text)
    if parsed.bpm != song.bpm or len(parsed.voices["Vocal"].bars) != song.length:
        raise ValueError("速度或小节数量不一致")
    for name, attr in (("Vocal", "vocal"), ("Ins", "instrumental")):
        expected = [[4 * i + Fraction(t, 4), p + song.shift, Fraction(d, 4)]
                    for i, bar in enumerate(bars) for t, p, d in getattr(bar, attr)]
        if expected != parsed.voices[name].notes:
            raise ValueError(f"{name} 声部转换后音符发生变化")
    if parsed.voices["Vocal"].chords != [(i * 4, chord_name(b.chord, song.tonic))
                                         for i, b in enumerate(bars)]:
        raise ValueError("和弦序列发生变化")
    return parsed


def export_score(root, song, bars):
    root = Path(root)
    text = score_abc(song, bars)
    root.mkdir(parents=True, exist_ok=True)
    save_json(root / "song.json", asdict(song))
    save_json(root / "bars.json", [asdict(b) for b in bars])
    (root / "lyrics.txt").write_text(song.lyrics + "\n", encoding="utf8")
    (root / "score.abc").write_text(text, encoding="utf8", newline="\n")
