import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import torch

from yue2.cuda_graph import GraphAR
from yue2.modeling_yue2 import YuE2ForCausalLM
from yue2.protocol import ABC_END, EOD, SongRequest, token_prefixes, Sampling
from yue2.storage import model_identity
from yue2.tokenization_yue2 import YuE2TextTokenizer

from .score import Song, save_json


@torch.inference_mode()
def check_batch(model, prefixes):
    inputs = [list(p) for p in prefixes[:3]]
    if len(inputs) < 2:
        raise ValueError("并行验证至少需要两首歌")
    graph = GraphAR(model, inputs, 6, independent=True,
                    attention_backend="sdpa" if os.name == "nt" else "flash", fuse_projections=True)
    logits = graph.prefill()
    similarities = []
    for i in range(4):
        top = logits[:, :EOD].topk(3).indices
        choices = top[torch.arange(len(inputs), device=top.device),
                      torch.arange(len(inputs), device=top.device) % 3]
        logits = graph.step(choices)
        for row, value in enumerate(choices.tolist()):
            inputs[row].append(value)
            seq = torch.tensor([inputs[row]], device=top.device)
            ref = model(seq, use_cache=False, logits_to_keep=1).logits[0, -1].float()
            cos = torch.cosine_similarity(ref, logits[row].float(), dim=0).item()
            if not cos > .999:
                raise ValueError((i, row, cos))
            similarities.append(cos)
            print("batch-check", i, row, round(cos, 7), flush=True)
    graph.close()
    return similarities


@torch.inference_mode()
def generate_batch(model, prefixes, sampling, gen):
    graph = GraphAR(model, prefixes, sampling.max_tokens, independent=True,
                    attention_backend="sdpa" if os.name == "nt" else "flash", fuse_projections=True)
    raw = graph.prefill()
    dev = raw.device
    batch = len(prefixes)
    done = torch.zeros(batch, device=dev, dtype=torch.bool)
    freq = torch.zeros((batch, raw.shape[-1]), device=dev, dtype=torch.float32)
    ones = torch.ones((batch, 1), device=dev, dtype=torch.float32)
    ids = []
    for i in range(sampling.max_tokens):
        logits = raw.float()
        logits[:, EOD:ABC_END] = -torch.inf
        logits[:, ABC_END + 1:] = -torch.inf
        if i < sampling.min_tokens:
            logits[:, ABC_END] = -torch.inf
        alpha = sampling.repetition_penalty ** freq
        logits = torch.where(logits < 0, logits * alpha, logits / alpha)
        top, order = torch.topk(logits, sampling.top_k, dim=1)
        top /= sampling.temperature
        p = top.softmax(-1)
        top.masked_fill_(p.cumsum(-1) - p > sampling.top_p, -torch.inf)
        gumbel = torch.empty_like(top).exponential_(generator=gen)
        index = (top - gumbel.log()).argmax(-1, keepdim=True)
        token = order.gather(1, index).flatten()
        token = torch.where(done, ABC_END, token)
        done |= token == ABC_END
        ids.append(token)
        freq.scatter_add_(1, token[:, None], ones)
        if len(ids) > sampling.penalty_window:
            freq.scatter_add_(1, ids[-sampling.penalty_window - 1][:, None], -ones)
        if i + 1 == sampling.max_tokens or (i % 32 == 31 and done.all().item()):
            break
        raw = graph.step(token)
    graph.close()
    out = []
    for seq in torch.stack(ids, dim=1).tolist():
        end = seq.index(ABC_END) if ABC_END in seq else len(seq)
        out.append((seq[:end], end == len(seq)))
    return out


def prompt(path):
    song = Song.load(path)
    return SongRequest(style=song.style, lyrics=song.lyrics, cot="full", id=path.stem)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("models/YuE2-3B"))
    p.add_argument("--inputs", type=Path, required=True)
    p.add_argument("--exclude", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--count", type=int, default=4096)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--limit", type=int, default=2400)
    p.add_argument("--temperature", type=float, default=.7)
    p.add_argument("--seed", type=int, default=7341)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    paths = [f for f in sorted(args.inputs.glob("*.json"))
             if args.exclude is None or not (args.exclude / f.name).is_file()]
    paths = paths[args.start:args.start + args.count]
    if not paths:
        raise ValueError(args.inputs)
    args.out.mkdir(parents=True)
    tokenizer = YuE2TextTokenizer(args.model / "qwen.tiktoken")
    sampling = Sampling(args.temperature, .90, 30, 1.005, 100, 32, args.limit)
    identity = model_identity(args.model)
    save_json(args.out / "teacher.json", {"model": identity, "sampling": asdict(sampling),
              "start": args.start, "seed": args.seed, "batch": args.batch, "inputs": [x.stem for x in paths]})
    model = YuE2ForCausalLM.from_pretrained(args.model, local_files_only=True,
                                           dtype=torch.bfloat16, low_cpu_mem_usage=True).cuda().eval()
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    t0, ntokens = time.perf_counter(), 0
    with (args.out / "scores.jsonl").open("x", encoding="utf8") as log:
        for start in range(0, len(paths), args.batch):
            files = paths[start:start + args.batch]
            requests = [prompt(f) for f in files]
            prefixes = [token_prefixes(request, tokenizer) for request in requests]
            if start == 0 and args.check:
                check_batch(model, prefixes)
            answers = generate_batch(model, prefixes, sampling, gen)
            for path, (ids, truncated) in zip(files, answers, strict=True):
                ntokens += len(ids)
                text = tokenizer.decode(ids)
                row = {"id": path.stem, "abc": text, "tokens": len(ids), "truncated": truncated}
                log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            seconds = time.perf_counter() - t0
            print(start + len(files), ntokens, round(seconds, 2), round(ntokens / seconds, 1),
                  round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)


if __name__ == "__main__":
    main()
