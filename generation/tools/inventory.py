import argparse
from pathlib import Path

from bach.score import Song, read_json, save_json


def entry(root):
    song = Song.load(root / "song.json")
    studio = read_json(root / "studio/mix.json")
    if (root / "remix").is_dir():
        name = read_json(root / "remix/mix.json")["name"]
        duration = read_json(root / name / "result.json")["audio_seconds"]
        beats = read_json(root / (name + "_grid.json"))["beats"]
    else:
        name = "studio"
        duration = studio["seconds"]
        beats = [i * 60 / song.bpm for i in range(song.length * 4 + 1)]
    cursor, sections = 0, []
    for part in song.sections:
        sections.append({"section": part.label, "bar": cursor + 1,
                         "time": max(0., beats[cursor * 4])})
        cursor += part.length
    result = {"folder": root.as_posix(), "title": song.title, "key": song.key,
              "genre": song.genre, "bpm": song.bpm, "bars": song.length, "take": name,
              "duration": duration, "studio_seconds": studio["seconds"], "sections": sections}
    minutes, seconds = divmod(round(duration), 60)
    chorus = next(s for s in sections if s["section"] == "chorus")
    print(root.as_posix(), song.title, song.key, song.bpm, song.genre, f"{minutes}:{seconds:02d}",
          round(chorus["time"], 2), name)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    rows = [entry(root) for root in args.roots]
    if args.out:
        save_json(args.out, rows)


if __name__ == "__main__":
    main()
