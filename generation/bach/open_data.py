import argparse
from pathlib import Path

import numpy as np

from .data import NC, NT, save_shard
from .patches import EOA, MUSIC, SOA, WIDTH, open_control
from .score import save_json
from .train import read_set


def remove_length(row):
    converted = row.copy()
    selected = np.flatnonzero(row[:, NT + NC])
    ctrl = converted[:, NT:NT + NC]
    for i in selected:
        if row[i, 0] == EOA:
            if row[i, WIDTH] != EOA or ctrl[i, 0] != SOA or not row[i - 1, NT + NC]:
                raise ValueError(i)
            ctrl[i] = open_control(ctrl[i - 1], advance=True)
        else:
            ctrl[i] = open_control(ctrl[i])
    if np.any(ctrl[selected, 0] != MUSIC) or np.any(ctrl[selected, 6]):
        raise ValueError("小节控制条件中包含终点信息")
    return converted


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    info = {}
    for split in ("valid", "train"):
        info[split] = {}
        for j, source in enumerate(args.data):
            inputs = read_set(source, split)
            rows = [remove_length(row) for row in inputs]
            counts = save_shard(args.out / f"{split}_{j:03d}.npz", rows)
            stops = sum(int((r[:, 0] == EOA).sum()) for r in rows)
            info[split][source.as_posix()] = {"packed": counts, "stops": stops}
            print(split, source, counts, stops, flush=True)
    save_json(args.out / "index.json", info)


if __name__ == "__main__":
    main()
