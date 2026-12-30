import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np

from .material import synthetic_song
from .patches import CTRL_SIZES, MUSIC, PITCHES, WIDTH, serialize
from .score import score_abc


NC = len(CTRL_SIZES)
NT = 2 * WIDTH
N_AUX = 10
DIM = NT + NC + 1 + N_AUX
PITCH_INDEX = {p: i + 1 for i, p in enumerate(PITCHES)}


def pack(song, slots, bars, condition=True):
    tok, ctrl, mask = serialize(song, slots, bars, condition).arrays()
    arr = np.zeros((len(tok), DIM), np.int16)
    arr[:, :NT] = tok.reshape(len(tok), NT)
    arr[:, NT:NT + NC] = ctrl
    arr[:, NT + NC] = mask
    indices = np.flatnonzero((ctrl[:, 0] == MUSIC) & (ctrl[:, 10] == 1))
    for t, bar in zip(indices, bars, strict=True):
        notes = bar.vocal or bar.instrumental
        arr[t, -N_AUX] = bar.chord + 1
        arr[t, -N_AUX + 1] = len(notes) + 1
        for k, (_, pitch, _) in enumerate(notes[:8]):
            arr[t, -8 + k] = PITCH_INDEX[pitch]
    if np.any(ctrl.max(axis=0) >= CTRL_SIZES) or ctrl.min() < 0:
        raise ValueError(ctrl.max(axis=0))
    return arr


def save_shard(file, songs):
    starts = np.cumsum([0] + [len(song) for song in songs], dtype=np.int64)
    data = np.concatenate(songs)
    with file.open("xb") as f:
        np.savez(f, starts=starts, data=data)
    return len(songs), int(starts[-1]), int(data[:, NT + NC].sum())


def make_shard(job):
    file, start, count, seed = job
    songs = []
    for i in range(start, start + count):
        song, slots, bars = synthetic_song(i, seed)
        if i == start or count < 100:
            score_abc(song, bars)
        songs.append(pack(song, slots, bars, False))
    return save_shard(file, songs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train", type=int, default=98304)
    parser.add_argument("--valid", type=int, default=512)
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed", type=int, default=44077)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for split, count, initial in (("valid", args.valid, args.train), ("train", args.train, 0)):
        for i in range(0, count, args.size):
            file = args.out / f"{split}_{i:07d}.npz"
            if file.exists():
                raise FileExistsError(file)
            jobs.append((file, initial + i, min(args.size, count - i), args.seed))
    start = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as pool:
        total = np.zeros(3, np.int64)
        for i, result in enumerate(pool.map(make_shard, jobs)):
            total += result
            if i % 8 == 0 or i + 1 == len(jobs):
                print(i + 1, total.tolist(), round(time.perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    main()
