import argparse
import os
from pathlib import Path
import time

import numpy as np
import torch
from yue2 import YuE2Pipeline, SongResult
from yue2.cuda_graph import GraphAR
from yue2.pipeline import SemanticResult, SymbolicPlan
from yue2.protocol import CODEC_OFFSET, CODEC_SIZE, MUSIC_END, Sampling, negative_prefix
from yue2.storage import identity

from .render import verify_recording
from .score import Song, read_json, save_json


@torch.inference_mode()
def semantic_batch(pipe, model, plans, sample):
    start = time.perf_counter()
    req = plans[0].request
    n = len(plans)
    if MUSIC_END + 1 != CODEC_OFFSET or sample.temperature <= 0:
        raise ValueError(sample)
    if any(p.request.seed != req.seed or p.request.guidance != req.guidance for p in plans):
        raise ValueError("同一个批次必须使用相同的种子及引导系数")
    prefixes = [p.prefix for p in plans]
    if req.guidance != 1:
        prefixes.extend(negative_prefix(p.request, pipe.tokenizer, p.abc_ids) for p in plans)
    graph = GraphAR(model, prefixes, sample.max_tokens, independent=True,
                    attention_backend="sdpa" if os.name == "nt" else "flash", fuse_projections=True)
    raw = graph.prefill()
    device = raw.device
    gen = torch.Generator(device=device).manual_seed(req.seed)
    history = []
    counts = torch.zeros(n, CODEC_SIZE + 1, device=device)
    complete = torch.zeros(n, dtype=torch.bool, device=device)
    ones = torch.ones(n, 1, device=device)
    for step in range(sample.max_tokens):
        # 仅使用音乐词表以及结束标记。各首歌曲有独立的重复惩罚窗口和结束条件。
        logits = raw[:, MUSIC_END:CODEC_OFFSET + CODEC_SIZE]
        if req.guidance != 1:
            pos, neg = logits.chunk(2)
            logits = neg + req.guidance * (pos - neg)
        scores = logits.float()
        if step < sample.min_tokens:
            scores[:, 0] = -torch.inf
        factor = sample.repetition_penalty ** counts
        scores = torch.where(scores < 0, scores * factor, scores / factor)
        values, order = scores.topk(sample.top_k, dim=-1)
        values.div_(sample.temperature)
        probs = values.softmax(-1)
        values.masked_fill_(probs.cumsum(-1) - probs > sample.top_p, -torch.inf)
        noise = torch.empty_like(values).exponential_(generator=gen)
        index = (values - noise.log()).argmax(-1, keepdim=True)
        token = order.gather(1, index).flatten().masked_fill(complete, 0)
        history.append(token)
        complete |= token == 0
        counts.scatter_add_(1, token[:, None], ones)
        if len(history) > sample.penalty_window:
            counts.scatter_add_(1, history[-sample.penalty_window - 1][:, None], -ones)
        if step % 500 == 499:
            print("semantic", step + 1, "done", complete.sum().item(), n,
                  round(time.perf_counter() - start, 2), flush=True)
        if step + 1 == sample.max_tokens or (step % 16 == 15 and complete.all().item()):
            break
        raw = graph.step((token + MUSIC_END).repeat(len(prefixes) // n))
    graph.close()
    seqs = torch.stack(history, dim=1).cpu().numpy()
    elapsed = time.perf_counter() - start
    results = []
    for p, row in zip(plans, seqs, strict=True):
        end = np.flatnonzero(row == 0)
        if not end.size:
            raise ValueError(f"{p.request.id} 的音频序列超过长度限制")
        tokens = (row[:end[0]] - 1).tolist()
        timing = {"batch_seconds": elapsed, "batch_size": n, "output_tokens": len(tokens) + 1}
        results.append(SemanticResult(p, tokens, timing, False))
    return results


def acoustic(pipe, root, semantic, config, name):
    dest = root / name
    if dest.exists():
        raise FileExistsError(dest)
    request = semantic.plan.request
    req_id = identity({"request": request.to_dict(), "config": config, "weights": pipe.weights})
    start = time.perf_counter()
    latents = pipe.synthesize(semantic)
    decoded = time.perf_counter()
    audio = pipe.decode(latents)
    stop = time.perf_counter()
    # 整首歌曲同一增益，留出 1 dB 的峰值余量再保存 PCM。
    gain = min(1., 10 ** (-1 / 20) / float(np.abs(audio).max()))
    times = {"abc": semantic.plan.timing, "semantic": semantic.timing,
             "nar_seconds": decoded - start, "vae_seconds": stop - decoded,
             "acoustic_seconds": stop - start, "pcm_gain": gain}
    result = SongResult(audio * gain, 48000, semantic, latents, config, pipe.weights, times, req_id)
    result.save_artifacts(dest)
    checks = verify_recording(dest, (root / "score.abc").read_text(encoding="utf8"),
                              Song.load(root / "song.json"))
    checks["acoustic_seconds"] = times["acoustic_seconds"]
    save_json(root / f"{name}_check.json", checks)
    print(root, checks, flush=True)


def generate(pipe, roots, args):
    sample = Sampling(temperature=args.temperature, top_p=args.top_p, repetition_penalty=args.penalty,
                      max_tokens=args.max_tokens)
    if len(set(roots)) != len(roots):
        raise ValueError("同一首歌只能加入一次")
    plans = []
    for root in roots:
        song = Song.load(root / "song.json")
        source = (root / "score.abc").read_text(encoding="utf8")
        if (root / args.name).exists() and not args.from_cache:
            raise FileExistsError(root / args.name)
        plans.append(pipe.plan(style=song.style, lyrics=song.lyrics, cot="full", abc=source,
                               seed=args.seed, cfg_scale=args.cfg, id=root.name))
    configs = []
    for i, plan in enumerate(plans):
        config = pipe.effective_config(plan.request, semantic_sampling=sample)
        config.update({"sampler": "bach.batch_render", "batch": [p.request.id for p in plans],
                       "index": i, "pcm_peak_db": -1})
        configs.append(config)
    cache = [root / (args.name + "_semantic") for root in roots]
    if args.from_cache:
        results = []
        for folder, plan, config in zip(cache, plans, configs, strict=True):
            data = read_json(folder / "sampling.json")
            if (SymbolicPlan.load(folder) != plan or config != data["config"]
                    or data["weights"] != pipe.weights):
                raise ValueError(folder)
            results.append(SemanticResult(plan, data["tokens"], data["timing"], False))
    else:
        if any(p.exists() for p in cache):
            raise FileExistsError(cache)
        results = semantic_batch(pipe, pipe._load_model(), plans, sample)
        for folder, result, config in zip(cache, results, configs, strict=True):
            result.plan.save(folder)
            save_json(folder / "sampling.json", {"timing": result.timing, "config": config,
                      "weights": pipe.weights, "tokens": result.tokens})
    for root, semantic, config in zip(roots, results, configs, strict=True):
        if args.from_cache and (root / args.name).is_dir():
            previous = SongResult.load(root / args.name)
            if previous.config != config or previous.semantic != semantic:
                raise ValueError(root)
            print("已校验", root, flush=True)
            continue
        acoustic(pipe, root, semantic, config, args.name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roots", type=Path, nargs="+")
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--name", default="performance")
    p.add_argument("--seed", type=int, default=7341)
    p.add_argument("--cfg", type=float, default=1.)
    p.add_argument("--temperature", type=float, default=1.)
    p.add_argument("--top-p", type=float, default=.95)
    p.add_argument("--penalty", type=float, default=1.2)
    p.add_argument("--max-tokens", type=int, default=6000)
    p.add_argument("--from-cache", action="store_true")
    args = p.parse_args()
    with YuE2Pipeline.from_pretrained(args.models / "YuE2-3B", vae=args.models / "YuE2-Vae",
                                     device="cuda", memory_budget_gib=52,
                                     local_files_only=True, progress=False) as pipe:
        generate(pipe, args.roots, args)


if __name__ == "__main__":
    main()
