import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from .data import DIM, NT, NC
from .model import Bach, Config
from .score import save_json


FIELDS = ("loss", "vocal_ce", "accomp_ce", "chord_ce", "pitch_ce", "count_ce",
          "vocal_acc", "accomp_acc", "chord_acc")


def read_set(root, split):
    rows = []
    for path in sorted(root.glob(f"{split}_*.npz")):
        with np.load(path, allow_pickle=False) as f:
            starts, data = f["starts"], f["data"]
        if data.shape != (starts[-1], DIM):
            raise ValueError(path)
        rows.extend(data[left:right] for left, right in zip(starts, starts[1:]))
    if not rows:
        raise FileNotFoundError((root, split))
    return rows


def group(rows, budget, rng):
    # 在长度相近的歌曲之间随机组批，控制显存占用。
    order = np.argsort(np.array([len(row) for row in rows]) + rng.random(len(rows)) * 12)
    batches = []
    block, length = [], 0
    for index in order:
        size = len(rows[index])
        if size > budget:
            raise ValueError(size)
        if max(length, size) * (len(block) + 1) > budget:
            batches.append(block)
            block, length = [], 0
        block.append(index)
        length = max(length, size)
    if block:
        batches.append(block)
    rng.shuffle(batches)
    return batches


def collate(rows, indices):
    size = max(len(rows[i]) for i in indices)
    x = np.zeros((len(indices), size, DIM), np.int16)
    for k, index in enumerate(indices):
        x[k, :len(rows[index])] = rows[index]
    selected = np.flatnonzero(x[:, 1:, NT + NC])
    return (torch.from_numpy(x).to(device="cuda", dtype=torch.long),
            torch.from_numpy(selected).to(device="cuda", dtype=torch.long))


def load_weights(path, device="cuda", dtype=torch.float32):
    path = Path(path)
    if path.suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as file:
            config = json.loads(file.metadata()["bach_config"])
            weights = {key: file.get_tensor(key) for key in file.keys()}
    elif path.suffix == ".pt":
        obj = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        config, weights = obj["config"], obj["weights"]
    else:
        raise ValueError(f"不支持的 BACH 权重格式 {path.suffix}")
    with torch.device("meta"):
        model = Bach(Config(**config))
    model.load_state_dict(weights, strict=True, assign=True)
    return model.to(device=device, dtype=dtype)


def store_weights(model, path, info):
    state = {k: v.detach().to("cpu", dtype=torch.bfloat16 if v.is_floating_point() else v.dtype)
             for k, v in model.state_dict().items()}
    with path.open("xb") as f:
        torch.save({"weights": state, "config": asdict(model.cfg), "training": info}, f)


def summary(metrics):
    return {name: round(float(x), 6) for name, x in zip(FIELDS, metrics.tolist(), strict=True)}


@torch.no_grad()
def evaluate(model, rows, batches):
    model.eval()
    metrics = torch.zeros(len(FIELDS), device="cuda")
    total = 0
    for indices in batches:
        x, selected = collate(rows, indices)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, items = model(x, selected)
        metrics += items * len(selected)
        total += len(selected)
    model.train()
    return summary(metrics / total)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--extra", type=Path)
    p.add_argument("--extra-count", type=int, default=0)
    p.add_argument("--init", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--budget", type=int, default=4096)
    p.add_argument("--lr", type=float, default=.00024)
    p.add_argument("--warmup", type=int, default=180)
    p.add_argument("--seed", type=int, default=7341)
    p.add_argument("--report", type=int, default=50)
    p.add_argument("--validate", type=int, default=800)
    p.add_argument("--checkpoint-every", type=int, default=1)
    p.add_argument("--limit-steps", type=int)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    save_json(args.out / "train.json", settings)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("训练需要支持 BF16 的 GPU")
    torch.set_float32_matmul_precision("high")
    rows = read_set(args.data, "train")
    valid = read_set(args.data, "valid")
    if args.extra:
        extra = read_set(args.extra, "train")
        chosen = rng.choice(len(extra), size=args.extra_count, replace=False)
        rows.extend(extra[i] for i in chosen)
    epochs = [group(rows, args.budget, rng) for _ in range(args.epochs)]
    val_batches = group(valid, args.budget, rng)
    total = sum(map(len, epochs))
    if args.limit_steps:
        total = min(total, args.limit_steps)
    if args.init:
        model = load_weights(args.init)
    else:
        with torch.device("cuda"):
            model = Bach()
    count = sum(p.numel() for p in model.parameters())
    print(json.dumps({"parameters": count, "train": len(rows), "valid": len(valid), "steps": total,
                      "epochs": list(map(len, epochs)), "device": torch.cuda.get_device_name()}))
    weights = [p for p in model.parameters() if p.ndim > 1]
    other = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([{"params": weights, "weight_decay": .1},
                             {"params": other, "weight_decay": 0}],
                            lr=args.lr, betas=(.9, .95), eps=1e-8, fused=True)
    run_start = stamp = time.perf_counter()
    info = {}
    step = examples = patches = 0
    metrics = torch.zeros(len(FIELDS), device="cuda")
    updates = 0
    model.train()
    for ep, batches in enumerate(epochs, 1):
        for bi, indices in enumerate(batches, 1):
            step += 1
            warm = min(args.warmup, max(1, total // 5))
            fraction = max(0, step - warm) / max(1, total - warm)
            rate = args.lr * min(step / warm, 1) * (.55 + .45 * math.cos(math.pi * fraction))
            for g in opt.param_groups:
                g["lr"] = rate
            x, selected = collate(rows, indices)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss, parts = model(x, selected)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True,
                                                 foreach=True)
            opt.step()
            patches += len(selected)
            examples += len(indices)
            metrics += parts
            updates += 1
            end_epoch = bi == len(batches) or step == total
            validate = step % args.validate == 0 or end_epoch
            if step in (1, 5, 20) or step % args.report == 0 or validate:
                info = {"step": step, "epoch": ep, "train": summary(metrics / updates),
                        "grad_norm": round(norm.item(), 4), "lr": round(rate, 9),
                        "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                        "songs": examples, "target_pairs": patches,
                        "step_s": round((time.perf_counter() - stamp) / updates, 4),
                        "elapsed_s": round(time.perf_counter() - run_start, 2)}
                if validate:
                    info["valid"] = evaluate(model, valid, val_batches)
                print(json.dumps(info), flush=True)
                with (args.out / "history.jsonl").open("a", encoding="utf8") as log:
                    log.write(json.dumps(info) + "\n")
                if end_epoch and (ep % args.checkpoint_every == 0 or step == total):
                    store_weights(model, args.out / f"epoch_{ep:02d}.pt", info)
                metrics.zero_()
                updates, stamp = 0, time.perf_counter()
            if step == total:
                return


if __name__ == "__main__":
    main()
