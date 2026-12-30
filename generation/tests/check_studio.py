import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
from yue2.storage import sha256_file

from bach.check import check_score, inspect_audio
from bach.score import read_json, save_json
from bach.singing_notes import SAMPLE_RATE, notes, phrases, sequence, timed


def midi_tracks(file, octave):
    midi = mido.MidiFile(str(file), charset="utf-8")
    tracks = {t.name: t for t in midi.tracks}
    for event in tracks["voice"]:
        if event.type in ("note_on", "note_off"):
            event.note += octave * 12
    return midi.ticks_per_beat, tracks


def check(root):
    score = check_score(root)
    dest = root / "studio"
    meta = read_json(dest / "singing.json")
    mix = read_json(dest / "mix.json")
    reference = Path(meta["voice"])
    for file, signature in (
        (root / "score.abc", meta["abc_sha256"]), (root / "backing.mid", meta["backing_sha256"]),
        (reference / "reference.flac", meta["reference_sha256"]),
        (root / "accompaniment.flac", mix["accompaniment_sha256"]),
    ):
        if signature != sha256_file(file):
            raise ValueError(file)
    if midi_tracks(root / "score.mid", meta["octave"]) != midi_tracks(dest / "performance.mid", 0):
        raise ValueError(dest / "performance.mid")
    song, musical = notes(root)
    beats = np.arange(song.length * 4 + 1) * (60. / song.bpm)
    events = timed(musical, beats, meta["octave"] * 12)
    if not len(events) == meta["notes"] == score["vocal_notes"]:
        raise ValueError(root)
    data, sr = sf.read(dest / "dry.flac", dtype="float32")
    if sr != SAMPLE_RATE or data.shape != (round(beats[-1] * sr),):
        raise ValueError((root, sr, data.shape))
    if not np.isfinite(data).all() or abs(data).max() >= .995:
        raise ValueError(dest / "dry.flac")
    records = read_json(dest / "notes.json")
    for group, info in zip(phrases(events), records, strict=True):
        start, end = max(0., group[0].start - .32), group[-1].end + .48
        expected = sequence(group, start, end)
        if any(info[key] != value for key, value in expected.items()):
            raise ValueError((root, info["first_bar"]))
        voice = data[round(start * sr):round(end * sr)]
        if np.std(voice) < .001:
            raise ValueError((root, info["first_bar"], "乐句静音"))
    inspect_audio(dest / "vocals.flac", float(beats[-1]))
    length = inspect_audio(dest / "mix.flac", mix["seconds"])
    inspect_audio(dest / "listen.mp3", length, .08)
    if abs(length - float(beats[-1])) > 4.:
        raise ValueError((length, beats[-1]))
    score.update({"phrases": len(records), "voice": reference.name, "octave": meta["octave"],
                  "studio_seconds": length, "voice_seconds": len(data) / sr, "dry_sample_rate": sr,
                  "mix_sha256": sha256_file(dest / "mix.flac")})
    print(root.as_posix(), song.title, len(events), len(records), round(length, 2), flush=True)
    return score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roots", type=Path, nargs="+")
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    with ThreadPoolExecutor(args.workers) as pool:
        records = list(pool.map(check, args.roots))
    if len({r["mix_sha256"] for r in records}) != len(records):
        raise ValueError("曲目中有完全相同的录音")
    save_json(args.out, records)


if __name__ == "__main__":
    main()
