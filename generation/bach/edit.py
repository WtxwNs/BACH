import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
import shutil

from third_party.yue2.abc_tools import parse_abc

from .midi import fluidsynth, write_midi
from .patches import serialize
from .prosody import schedule
from .score import Bar, CHORDS, Song, chord_name, export_score, read_json, save_json, verify_abc


def from_abc(source, path):
    song = Song.load(source / "song.json")
    original = read_json(source / "bars.json")
    before = parse_abc((source / "score.abc").read_text(encoding="utf8"))
    score = parse_abc(path.read_text(encoding="utf8"))
    if score.sections != before.sections or score.bpm != song.bpm:
        raise ValueError("请保留原谱的段落位置与速度")
    harmonies = score.voices["Vocal"].chords
    symbols = {chord_name(i, song.tonic): i for i in range(len(CHORDS))}
    if ([t for t, _ in harmonies] != list(range(0, 4 * song.length, 4))
            or score.voices["Ins"].chords or any(c not in symbols for _, c in harmonies)):
        raise ValueError("每小节需要在 Vocal 声部第一拍标明一个支持的和弦")
    rows = [{"chord": symbols[c], "vocal": [], "instrumental": []} for _, c in harmonies]
    for name, attr in (("Vocal", "vocal"), ("Ins", "instrumental")):
        part, old = score.voices[name], before.voices[name]
        if part.bars != old.bars or part.keys != old.keys:
            raise ValueError(f"请保留原谱的调号与拍号 {name}")
        for onset, pitch, length in part.notes:
            index, local = divmod(onset, 4)
            if (local * 4).denominator != 1 or (length * 4).denominator != 1 or local + length > 4:
                raise ValueError((name, index + 1, onset, length))
            rows[index][attr].append([int(local * 4), pitch - song.shift, int(length * 4)])
    verify_abc(song, [Bar.from_dict(row) for row in rows], score.text)
    edited = {}
    for i, (a, b) in enumerate(zip(original, rows, strict=True), 1):
        if a != b:
            edited[str(i)] = {k: v for k, v in b.items() if a[k] != v}
    return edited


def reuse_studio(source, dest, soundfont):
    import numpy as np
    from .singing_notes import notes, timed
    from .studio import concert_midi, digest, studio_mix

    old = source / "studio"
    singing = read_json(old / "singing.json")
    if (singing["abc_sha256"] != digest(source / "score.abc")
            or singing["backing_sha256"] != digest(source / "backing.mid")
            or read_json(source / "alignment.json") != read_json(dest / "alignment.json")):
        raise ValueError("音节或原始乐谱与录音信息不一致")
    target = dest / "studio"
    target.mkdir()
    fluidsynth(dest, soundfont)
    for name in ("dry.flac", "notes.json"):
        shutil.copyfile(old / name, target / name)
        if digest(old / name) != digest(target / name):
            raise ValueError(name)
    song, events = notes(dest)
    beats = np.arange(song.length * 4 + 1) * (60. / song.bpm)
    concert_midi(dest, target / "performance.mid", singing["octave"],
                 timed(events, beats, singing["octave"] * 12))
    singing.update(abc_sha256=digest(dest / "score.abc"), backing_sha256=digest(dest / "backing.mid"),
                   reused_from=old.as_posix(), dry_sha256=digest(old / "dry.flac"))
    save_json(target / "singing.json", singing)
    studio_mix(dest, target)


def editable(source, changes, out, preserve_vocal=False):
    song = Song.load(source / "song.json")
    original = [Bar.from_dict(item) for item in read_json(source / "bars.json")]
    before = verify_abc(song, original, (source / "score.abc").read_text(encoding="utf8"))
    edited = original.copy()
    slots, alignment = schedule(song)
    altered = {}
    for key, change in changes.items():
        bar = int(key)
        idx = bar - 1
        if (str(bar) != key or not 1 <= bar <= song.length or not change
                or set(change) - {"instrumental", "chord", "vocal"}):
            raise ValueError(key)
        item = Bar.from_dict({**asdict(original[idx]), **change})
        if len(item.vocal) != slots[idx].count:
            raise ValueError(f"第 {bar} 小节的人声音符数量与歌词音节数量不符")
        if item == original[idx]:
            raise ValueError(f"第 {bar} 小节没有修改内容")
        if preserve_vocal and item.vocal != original[idx].vocal:
            raise ValueError("人声旋律发生变化，请用新谱重新演唱")
        edited[idx] = item
        altered[key] = sorted(change)
    if not altered:
        raise ValueError("请指定要修改的小节")
    out.mkdir(parents=True)
    export_score(out, song, edited)
    write_midi(out)
    after = verify_abc(song, edited, (out / "score.abc").read_text(encoding="utf8"))
    for name, stream in (("Vocal", "vocal"), ("Ins", "instrumental")):
        changed = {int(k) - 1 for k, v in altered.items() if stream in v}
        unmodified = [[note for note in score.voices[name].notes if int(note[0] // 4) not in changed]
                      for score in (before, after)]
        if unmodified[0] != unmodified[1]:
            raise ValueError(f"{name} 在指定小节之外发生变化")
    reusable = before.voices["Vocal"].notes == after.voices["Vocal"].notes
    save_json(out / "edit.json", {"original": source.as_posix(), "changes": changes,
              "edited_measures": sorted(map(int, changes)), "unchanged_vocal_notes": reusable,
              "unchanged_chords": before.voices["Vocal"].chords == after.voices["Vocal"].chords})
    save_json(out / "alignment.json", alignment)
    save_json(out / "chain.json", serialize(song, slots, edited).report())
    return reusable


def vocal_octave(source, shift):
    if shift not in (-1, 1):
        raise ValueError(shift)
    bars = [Bar.from_dict(item) for item in read_json(source / "bars.json")]
    return {str(i): {"vocal": [[start, pitch + 12 * shift, length]
                               for start, pitch, length in bar.vocal]}
            for i, bar in enumerate(bars, 1) if bar.vocal}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--changes", type=Path)
    group.add_argument("--abc", type=Path)
    group.add_argument("--vocal-octave", type=int, choices=(-1, 1))
    p.add_argument("--out", type=Path, required=True)
    audio = p.add_mutually_exclusive_group()
    audio.add_argument("--reuse-voice", action="store_true")
    audio.add_argument("--reuse-studio", action="store_true")
    p.add_argument("--name", default="performance")
    p.add_argument("--soundfont", type=Path, default=Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"))
    args = p.parse_args()
    if args.abc:
        changes = from_abc(args.source, args.abc)
    elif args.changes:
        changes = read_json(args.changes)
    else:
        changes = vocal_octave(args.source, args.vocal_octave)
    if (args.reuse_voice or args.reuse_studio) and not args.soundfont.is_file():
        raise FileNotFoundError(args.soundfont)
    shared = editable(args.source, changes, args.out, args.reuse_voice or args.reuse_studio)
    if (args.reuse_voice or args.reuse_studio) and not shared:
        raise ValueError("人声旋律发生变化，请用新谱重新演唱")
    if args.reuse_studio:
        reuse_studio(args.source, args.out, args.soundfont)
    if args.reuse_voice:
        from .mix import mix

        vocals = args.source / f"{args.name}_stems" / "vocals.flac"
        with vocals.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        mix(args.out, args.soundfont, name=args.name, source=args.source)
        save_json(args.out / "source_vocals.json", {"source": vocals.as_posix(), "sha256": digest})
    print(args.out, flush=True)


if __name__ == "__main__":
    main()
