import argparse
from dataclasses import replace
from pathlib import Path
import shutil

import numpy as np
import soundfile as sf

from .patches import serialize
from .prosody import schedule
from .score import Song, Bar, export_score, verify_abc, read_json, save_json


def prepare(item, out):
    source = Path(item["source"])
    root = out / item["id"]
    root.mkdir(parents=True)
    song = Song.load(source / "song.json")
    bars = [Bar.from_dict(b) for b in read_json(source / "bars.json")]
    score = verify_abc(song, bars, (source / "score.abc").read_text(encoding="utf8"))
    style = (f'{item["language"]}, {item["singer"]}, {item["tone"]}, a cappella, dry isolated '
             f'lead vocal track, single unaccompanied singer, close microphone, precise timing, '
             f'{song.bpm} BPM, 4/4, {"minor" if song.minor else "major"} key')
    voice = replace(song, style=style)
    notes = [replace(b, instrumental=()) for b in bars]
    export_score(root, voice, notes)
    slots, alignment = schedule(voice)
    save_json(root / "chain.json", serialize(voice, slots, notes).report())
    save_json(root / "alignment.json", alignment)
    save_json(root / "source.json", item)
    written = verify_abc(voice, notes, (root / "score.abc").read_text(encoding="utf8"))
    if written.voices["Vocal"].notes != score.voices["Vocal"].notes or written.voices["Ins"].notes:
        raise ValueError(root)
    shutil.copyfile(source / "backing.mid", root / "backing.mid")
    return root


def energy(path):
    wave, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != 48000:
        raise ValueError(path)
    return float(np.mean(wave ** 2))


def measure(root):
    folder = root / "performance_stems"
    voice = energy(folder / "vocals.flac")
    other = energy(folder / "instruments.flac")
    source = Path(read_json(root / "source.json")["source"]) / "performance_stems"
    initial = energy(source / "vocals.flac") / energy(source / "instruments.flac")
    data = {"voice_to_residual_db": float(10 * np.log10(voice / other)),
            "original_voice_to_residual_db": float(10 * np.log10(initial))}
    save_json(root / "levels.json", data)
    print(root, data, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--voices", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--measure", action="store_true")
    args = p.parse_args()
    items = read_json(args.voices)
    for item in items:
        if args.measure:
            measure(args.out / item["id"])
        else:
            print(prepare(item, args.out), flush=True)


if __name__ == "__main__":
    main()
