import argparse
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path

import mido
import numpy as np
import soundfile as sf
from yue2.storage import identity, sha256_file, verify_result

from .patches import serialize
from .prosody import schedule
from .score import Song, Bar, read_json, save_json, verify_abc


def check_midi(file, score, seconds):
    midi = mido.MidiFile(str(file), charset="utf8")
    if not math.isclose(midi.length, seconds, abs_tol=.002):
        raise ValueError((file, midi.length, seconds))
    tracks = {t.name: t for t in midi.tracks}
    if file.stem == "backing" and "voice" in tracks:
        raise ValueError(file)
    for key, track in tracks.items():
        tick = 0
        active = {}
        notes = []
        for message in track:
            tick += message.time
            if message.type not in ("note_on", "note_off"):
                continue
            if message.type == "note_on" and message.velocity:
                if message.note in active:
                    raise ValueError((file, key, tick, message))
                active[message.note] = tick
            else:
                start = active.pop(message.note)
                if tick <= start:
                    raise ValueError((file, key, tick))
                notes.append((start, message.note, tick - start))
        if active:
            raise ValueError((file, key, active))
        if key in ("voice", "instrument"):
            part = score.voices[{"voice": "Vocal", "instrument": "Ins"}[key]]
            tpq = midi.ticks_per_beat
            if notes != [(t * tpq, p, d * tpq) for t, p, d in part.notes]:
                raise ValueError((file, key))
    for key, stream in (("voice", "Vocal"), ("instrument", "Ins")):
        if score.voices[stream].notes and key not in tracks and (file.stem == "score" or key != "voice"):
            raise ValueError((file, key))


def check_score(root):
    song = Song.load(root / "song.json")
    bars = [Bar.from_dict(b) for b in read_json(root / "bars.json")]
    text = (root / "score.abc").read_text(encoding="utf8")
    score = verify_abc(song, bars, text)
    slots, mapping = schedule(song)
    if (root / "lyrics.txt").read_text(encoding="utf8").strip() != song.lyrics:
        raise ValueError(root / "lyrics.txt")
    if identity(mapping) != identity(read_json(root / "alignment.json")):
        raise ValueError(root / "alignment.json")
    run = read_json(root / "generation.json") if (root / "generation.json").is_file() else None
    open_form = run is not None and run["settings"].get("open_form", False)
    if identity(serialize(song, slots, bars, open_form=open_form).report()) != identity(read_json(root / "chain.json")):
        raise ValueError(root / "chain.json")
    for slot, item in zip(slots, bars, strict=True):
        if slot.count != len(item.vocal):
            raise ValueError((root, slot))
    for file in ("score.mid", "backing.mid"):
        check_midi(root / file, score, song.length * 240 / song.bpm)
    stats = {"root": root.as_posix(), "title": song.title, "bars": song.length, "bpm": song.bpm,
             "key": song.key, "vocal_notes": len(score.voices["Vocal"].notes),
             "instrumental_notes": len(score.voices["Ins"].notes),
             "simultaneous_bars": sum(bool(b.instrumental and b.vocal) for b in bars),
             "abc_sha256": sha256_file(root / "score.abc")}
    if run is not None:
        for b, record in zip(bars, run["bars"], strict=True):
            if "reprise_from" in record:
                if b != bars[record["reprise_from"] - 1]:
                    raise ValueError((root, record))
            elif b.streams() != (record["vocal"], record["accompaniment"]):
                raise ValueError((root, b))
        stats.update({"checkpoint": run["checkpoint"], "score_generation_seconds": run["seconds"]})
    return stats


def inspect_audio(file, seconds=None, tolerance=.004):
    with sf.SoundFile(file) as audio:
        duration = len(audio) / audio.samplerate
        if audio.samplerate != 48000 or audio.channels != 2 or not duration > 1:
            raise ValueError(file)
        if seconds is not None and abs(duration - seconds) > tolerance:
            raise ValueError((file, duration, seconds))
        energy = 0.
        for block in audio.blocks(blocksize=262144, dtype="float32"):
            energy += np.square(block).sum(dtype=np.float64)
        if not math.isfinite(energy) or energy / len(audio) < 1.e-8:
            raise ValueError(file)
    return duration


def check_recording(root, name):
    song = Song.load(root / "song.json")
    target = root / name
    request = read_json(target / "request.json")
    plan = read_json(target / "plan.json")
    config = read_json(target / "config.json")
    receipt = verify_result(target)
    if any(receipt["truncated"].values()) or plan["timing"]["output_tokens"] != 0:
        raise ValueError(target / "result.json")
    if receipt["identity"] != identity({"request": request, "config": config, "weights": receipt["weights"]}):
        raise ValueError(target / "request.json")
    abc = (root / "score.abc").read_text(encoding="utf8")
    if not (abc == request["abc"] == plan["abc"] == (target / "score.abc").read_text(encoding="utf8")):
        raise ValueError(target / "score.abc")
    if plan["request"] != request or request["lyrics"] != song.lyrics or request["style"] != song.style:
        raise ValueError(target / "plan.json")
    for file, digest in read_json(target / "plan_manifest.json").items():
        if sha256_file(target / file) != digest:
            raise ValueError(target / file)
    for key, fn in (("prefix", "prefix.npy"), ("abc_ids", "abc_tokens.npy")):
        if np.load(target / fn, allow_pickle=False).tolist() != plan[key]:
            raise ValueError(target / fn)
    audio = target / "audio.flac"
    duration = inspect_audio(audio, receipt["audio_seconds"])
    mp3 = root / ("listen.mp3" if name == "performance" else name + ".mp3")
    inspect_audio(mp3, duration, .08)
    stems = root / (name + "_stems")
    for file in ("vocals.flac", "instruments.flac"):
        inspect_audio(stems / file, duration)
    if not read_json(stems / "speech_check.json")["transcription"]:
        raise ValueError(stems)
    grid = read_json(root / (name + "_grid.json"))
    beats = np.asarray(grid["beats"])
    if beats.shape != (song.length * 4 + 1,) or not np.all(np.diff(beats) > 0):
        raise ValueError((root, name))
    return duration


def check_all(root):
    result = check_score(root)
    name = read_json(root / "remix" / "mix.json")["name"]
    duration = check_recording(root, name)
    if name != "performance":
        check_recording(root, "performance")
    remixed = inspect_audio(root / "remix" / "mix.flac")
    inspect_audio(root / "remix" / "listen.mp3", remixed, .08)
    inspect_audio(root / "remix" / "accompaniment.flac")
    inspect_audio(root / "accompaniment.flac")
    grid = read_json(root / (name + "_grid.json"))
    if abs(remixed - duration) > 4 or abs(grid["end"] - duration) > 5:
        raise ValueError((root, duration, remixed, grid["end"]))
    result.update({"take": name, "duration": duration, "remix_duration": remixed,
                   "sample_rate": 48000, "channels": 2, "external_score": True})
    print(root, result["title"], result["bars"], round(duration, 3), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    fn = check_score if args.score_only else check_all
    with ThreadPoolExecutor(args.workers) as pool:
        checks = list(pool.map(fn, args.roots))
    if len(set(c["abc_sha256"] for c in checks)) != len(checks):
        raise ValueError("存在内容重复的整首乐谱")
    if args.out:
        save_json(args.out, checks)
    print(len(checks), "首歌曲通过校验")


if __name__ == "__main__":
    main()
