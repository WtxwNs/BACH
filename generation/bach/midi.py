import argparse
import math
from pathlib import Path
import subprocess
import tempfile

import mido
from third_party.yue2.abc_tools import parse_abc

from .score import CHORDS, ROOTS, TONES, Song, chord_name


TPQ = 480
BAR = 4 * TPQ
BEAT = TPQ
SIXTEENTH = TPQ // 4
PARTS = {"voice": (0, 73, 105, 64), "instrument": (1, 0, 92, 58), "chords": (2, 4, 82, 42),
         "bass": (3, 33, 93, 64), "strings": (4, 48, 58, 82), "drums": (9, 0, 86, 64),
         "guitar": (5, 25, 78, 84)}


class Arrangement:
    def __init__(self, song):
        self.song = song
        self.events = {k: [] for k in PARTS}
        self.markers = []

    def add(self, part, start, pitch, length, velocity):
        pitch, begin, finish = int(pitch), round(start), round(start + length)
        if not 0 <= pitch <= 127 or begin < 0 or finish <= begin:
            raise ValueError((part, start, pitch, length))
        channel = PARTS[part][0]
        on = mido.Message("note_on", channel=channel, note=pitch, velocity=int(max(1, min(124, velocity))))
        off = mido.Message("note_off", channel=channel, note=pitch, velocity=0)
        self.events[part].extend(((begin, 1, on), (finish, 0, off)))

    def write(self, path, include_voice):
        midi = mido.MidiFile(type=1, ticks_per_beat=TPQ, charset="utf-8")
        meta = midi.add_track("BACH")
        meta.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(self.song.bpm)))
        meta.append(mido.MetaMessage("time_signature", numerator=4, denominator=4))
        meta.append(mido.MetaMessage("key_signature", key=self.song.key))
        last = 0
        for onset, label in self.markers:
            meta.append(mido.MetaMessage("marker", text=label, time=onset - last))
            last = onset
        meta.append(mido.MetaMessage("end_of_track", time=self.song.length * BAR - last))
        for part, events in self.events.items():
            if not events or (part == "voice" and not include_voice):
                continue
            channel, program, volume, pan = PARTS[part]
            if part == "chords" and self.song.genre in ("folk", "country", "ballad"):
                program = 0
            if part == "guitar" and self.song.genre in ("funk", "rock"):
                program = 27
            track = midi.add_track(part)
            if channel != 9:
                track.append(mido.Message("program_change", channel=channel, program=program))
            for control, val in ((7, volume), (10, pan), (91, 18 if channel != 9 else 9)):
                track.append(mido.Message("control_change", channel=channel, control=control, value=val))
            last = 0
            for t, _, msg in sorted(events, key=lambda e: (e[0], e[1])):
                track.append(msg.copy(time=t - last))
                last = t
        midi.save(str(path))


def voice_lead(tones, previous):
    choices = []
    for inversion in range(len(tones)):
        pitch_order = tones[inversion:] + tones[:inversion]
        for low in range(48, 64):
            if low % 12 != pitch_order[0]:
                continue
            voicing = [low]
            for pc in pitch_order[1:]:
                voicing.append(voicing[-1] + (pc - voicing[-1]) % 12)
            motion = sum(min(abs(p - q) for q in previous) for p in voicing) if previous else 0
            cost = motion + .5 * abs(sum(voicing) / len(voicing) - 60) + max(0, voicing[-1] - 69)
            choices.append((cost, voicing))
    return min(choices)[1]


def arrange_bar(mix, index, label, local, count, chord, previous):
    song = mix.song
    beat = index * BAR
    strong = label in ("chorus", "post-chorus", "interlude")
    sparse = label in ("intro", "outro") or (label == "bridge" and local < count // 2)
    acoustic = song.genre in ("country", "folk", "ballad")
    sync = song.genre in ("soul", "funk")
    last = index == song.length - 1
    accents = (9 if strong else -8 if sparse else 0) + (local % 2) * 2
    shift = song.shift
    bass = 36 + (ROOTS[chord] + shift) % 12
    tones = [(p + shift) % 12 for p in TONES[chord]]
    harmony = voice_lead(tones, previous)
    if sparse or last:
        bass_steps = [(0, 0, 15)]
    elif sync:
        bass_steps = [(0, 0, 3), (3, 12, 1), (6, 7, 2), (8, 0, 3), (11, 7, 2), (14, 12, 1)]
    elif acoustic:
        bass_steps = [(0, 0, 7), (8, 7 if local % 2 else 0, 7)]
    else:
        bass_steps = [(0, 0, 5), (6, 7, 2), (8, 0, 5), (14, 12, 2)]
    for pos, interval, dur in bass_steps:
        if interval == 7 and (bass + 7) % 12 not in tones:
            interval = 0
        mix.add("bass", beat + pos * SIXTEENTH, bass + interval, dur * SIXTEENTH - 18,
                (80 if pos % 8 == 0 else 66) + accents)
    hits = (0,) if sparse or last else (0, 3, 7, 10, 14) if sync else (0, 6, 10) if strong else (0, 8)
    for k, pos in enumerate(hits):
        end = hits[k + 1] if k + 1 < len(hits) else 16
        for j, note in enumerate(harmony):
            mix.add("chords", beat + pos * SIXTEENTH + 7 * j, note,
                    (end - pos) * SIXTEENTH * (.53 if sync else .89),
                    65 + accents - 4 * (pos % 8 != 0) + j * 2)
    if not last and (acoustic or strong or sync):
        if acoustic:
            pattern = (0, 2, 1, 2, 0, 1, 2, 1) if local % 2 == 0 else (0, 1, 2, 1, 0, 2, 1, 2)
            for k, j in enumerate(pattern):
                pitch = harmony[j] + 12
                mix.add("guitar", beat + k * TPQ / 2 + 8 * (k % 2), pitch,
                        TPQ * (.45 if k == 7 else .82), (54 if k % 2 else 68) + accents)
        else:
            for pos in ((2, 5, 10, 13, 15) if sync else (2, 6, 10, 14)):
                for k, pitch in enumerate(reversed(harmony[-3:])):
                    mix.add("guitar", beat + pos * SIXTEENTH + 6 * k, pitch + 12,
                            SIXTEENTH * .78, 49 + accents + 3 * k)
    if (strong or last or label == "pre-chorus") and not sync:
        for note in harmony:
            mix.add("strings", beat, note + 12, BAR - 24, 49 + accents)
    if not sparse and not last:
        kick = (0, 6, 8, 11, 14) if sync else (0, 6, 8, 10) if strong else (0, 8)
        for pos in kick:
            mix.add("drums", beat + pos * SIXTEENTH, 36, 100, 83 + accents - (pos % 8 != 0) * 12)
        for pos in (4, 12):
            mix.add("drums", beat + pos * SIXTEENTH + 12, 38 if strong or not acoustic else 37,
                    120, 76 + accents)
        for k in range(8):
            pitch = 46 if k == 7 and local % 4 == 3 else 42
            mix.add("drums", beat + k * TPQ / 2 + 9 * (k % 2), pitch, 84,
                    48 + accents + (k % 2 == 0) * 12)
        if local == 0 and strong:
            mix.add("drums", beat, 49, 380, 71)
        if local == count - 1 and label != "verse":
            for k, pitch in enumerate((45, 43, 41)):
                mix.add("drums", beat + (13 + k) * SIXTEENTH, pitch, 92, 58 + k * 8)
    return harmony


def write_midi(root):
    song = Song.load(root / "song.json")
    score = parse_abc((root / "score.abc").read_text(encoding="utf8"))
    if score.bpm != song.bpm or score.voices["Vocal"].time != song.length * 4:
        raise ValueError("乐谱的速度和长度与歌曲配置不一致")
    mix = Arrangement(song)
    for name, part in (("Vocal", "voice"), ("Ins", "instrument")):
        for onset, pitch, duration in score.voices[name].notes:
            mix.add(part, TPQ * onset, pitch, TPQ * duration, 86 if onset % 2 == 0 else 78)
    chords = dict(score.voices["Vocal"].chords)
    symbols = {chord_name(i, song.tonic): i for i in range(len(CHORDS))}
    if set(chords) != set(range(0, song.length * 4, 4)):
        raise ValueError("伴奏编排要求每个小节的第一拍指定一个和弦")
    previous = []
    i = 0
    for section in song.sections:
        mix.markers.append((i * BAR, section.label))
        for local in range(section.length):
            previous = arrange_bar(mix, i, section.label, local, section.length,
                                   symbols[chords[i * 4]], previous)
            i += 1
    mix.write(root / "score.mid", True)
    mix.write(root / "backing.mid", False)
    full = mido.MidiFile(str(root / "score.mid"))
    tracks = {t.name: t for t in full.tracks}
    for part, name in (("voice", "Vocal"), ("instrument", "Ins")):
        actual = []
        tick = 0
        for msg in tracks.get(part, ()):
            tick += msg.time
            if msg.type == "note_on":
                actual.append((tick, msg.note))
        expected = [(t * TPQ, p) for t, p, _ in score.voices[name].notes]
        if actual != expected:
            raise ValueError(f"MIDI 音符不一致 {name}")
    if not math.isclose(full.length, song.length * 240 / song.bpm, abs_tol=.002):
        raise ValueError(full.length)
    return full.length


def fluidsynth(root, soundfont, midi="backing", name="accompaniment"):
    import imageio_ffmpeg

    work = Path(".work/audio")
    work.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as scratch:
        path = Path(scratch) / "render.wav"
        subprocess.run(["fluidsynth", "-ni", "-q", "-T", "wav", "-O", "float", "-r", "48000",
                        "-g", "0.64", "-F", str(path), str(soundfont), str(root / f"{midi}.mid")],
                       check=True)
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-n", "-i", str(path),
                        "-af", "loudnorm=I=-16:LRA=12:TP=-1.5", "-ar", "48000", "-sample_fmt", "s32",
                        str(root / f"{name}.flac")], check=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--soundfont", type=Path, default=Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"))
    p.add_argument("--guide", action="store_true")
    p.add_argument("--midi-only", action="store_true")
    args = p.parse_args()
    for root in args.roots:
        print(root, write_midi(root))
        if not args.midi_only:
            fluidsynth(root, args.soundfont)
            if args.guide:
                fluidsynth(root, args.soundfont, "score", "guide")


if __name__ == "__main__":
    main()
