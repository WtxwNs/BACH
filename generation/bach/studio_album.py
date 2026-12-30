import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .score import read_json
from .studio import instrument, sing, studio_mix


def main():
    p = argparse.ArgumentParser(description="分配每首歌的音色与八度，在 GPU 合成人声的同时混合前一首歌曲")
    p.add_argument("--jobs", type=Path, default=Path("prompts/studio.json"))
    p.add_argument("--index", type=int, nargs="+")
    p.add_argument("--model", type=Path, default=Path("models/SoulX-Singer/model.pt"))
    p.add_argument("--voices", type=Path, default=Path("runs/voices"))
    p.add_argument("--seed", type=int, default=7341)
    args = p.parse_args()
    jobs = read_json(args.jobs)
    indices = args.index if args.index else list(range(len(jobs)))
    if min(indices) < 0 or max(indices) >= len(jobs) or len(indices) != len(set(indices)):
        raise ValueError(indices)
    chosen = [(Path(jobs[i][0]), args.voices / jobs[i][1], jobs[i][2]) for i in indices]
    for root, voice, octave in chosen:
        if (root / "studio").exists():
            raise FileExistsError(root / "studio")
        if not -2 <= octave <= 1:
            raise ValueError(octave)
        for path in (voice / "reference.flac", root / "accompaniment.flac", root / "score.mid"):
            if not path.is_file():
                raise FileNotFoundError(path)
    model = instrument(args.model)
    pending = []
    with ThreadPoolExecutor(2) as pool:
        for root, voice, octave in chosen:
            if len(pending) == 2:
                pending.pop(0).result()
            sing(root, root / "studio", voice, model, octave=octave, seed=args.seed)
            pending.append(pool.submit(studio_mix, root, root / "studio"))
        for task in pending:
            task.result()


if __name__ == "__main__":
    main()
