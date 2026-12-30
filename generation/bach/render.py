import argparse
from pathlib import Path
import time

import numpy as np
import soundfile as sf
from yue2 import YuE2Pipeline, SongResult

from third_party.yue2.abc_tools import parse_abc
from .score import Song, save_json


def verify_recording(dest, source, song):
    restored = SongResult.load(dest)
    if any(restored.truncated.values()):
        raise ValueError(f"生成达到长度上限 {restored.truncated}")
    if restored.abc != source or restored.semantic.plan.request.lyrics != song.lyrics:
        raise ValueError("音频生成记录与输入乐谱或歌词不一致")
    if restored.semantic.plan.timing["output_tokens"] != 0:
        raise ValueError("指定乐谱没有被直接使用")
    signal = restored.audio
    info = sf.info(dest / "audio.flac")
    if info.channels != 2 or info.samplerate != 48000 or not np.isfinite(signal).all():
        raise ValueError(info)
    rms = float(np.mean(signal ** 2) ** .5)
    if rms < 1e-4:
        raise ValueError(rms)
    score = parse_abc(source)
    duration = float(score.voices["Vocal"].time * 60 / score.bpm)
    check = {
        "score_seconds": duration, "audio_seconds": info.frames / info.samplerate,
        "sample_rate": info.samplerate, "channels": info.channels, "frames": info.frames,
        "peak": float(np.abs(signal).max()), "rms": rms, "truncated": restored.truncated,
        "external_score": restored.semantic.plan.timing["output_tokens"] == 0,
        "semantic_tokens": len(restored.semantic.tokens),
        "vocal_notes": len(score.voices["Vocal"].notes), "instrumental_notes": len(score.voices["Ins"].notes),
    }
    return check


def sing(pipe, root, settings):
    song = Song.load(root / "song.json")
    src = (root / "score.abc").read_text(encoding="utf8")
    score = parse_abc(src)
    expected = float(score.voices["Vocal"].time * 60 / score.bpm)
    dest = root / settings.name
    if dest.exists():
        raise FileExistsError(dest)
    print(root, "score_seconds", expected, flush=True)
    start = time.perf_counter()

    def progress(stage, completed, total):
        if completed == total or completed % 8 == 0:
            print(stage, completed, total, round(time.perf_counter() - start, 2), flush=True)

    n = 0

    def heartbeat(phase, token):
        nonlocal n
        n += 1
        if n % 1000 == 0:
            print(phase, n, round(time.perf_counter() - start, 2), flush=True)

    result = pipe(style=song.style, lyrics=song.lyrics, cot="full", abc=src, seed=settings.seed,
                  cfg_scale=settings.cfg, id=root.name, semantic_sampling={
                      "temperature": settings.temperature, "top_p": settings.top_p,
                      "repetition_penalty": settings.penalty, "max_tokens": settings.max_tokens,
                  }, on_progress=progress, on_token=heartbeat)
    result.save_artifacts(dest)
    checks = verify_recording(dest, src, song)
    checks["seconds"] = round(time.perf_counter() - start, 3)
    save_json(root / f"{settings.name}_check.json", checks)
    print(root, checks, flush=True)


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
    p.add_argument("--max-tokens", type=int, default=9000)
    p.add_argument("--memory", type=float, default=36)
    args = p.parse_args()
    with YuE2Pipeline.from_pretrained(args.models / "YuE2-3B", vae=args.models / "YuE2-Vae",
                                     device="cuda", memory_budget_gib=args.memory,
                                     local_files_only=True, progress=False) as pipe:
        for root in args.roots:
            sing(pipe, root, args)


if __name__ == "__main__":
    main()
