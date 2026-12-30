import argparse
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
import gc
from pathlib import Path
import re
import subprocess
import time

import torch

from .compose import Sampling, run
from .midi import fluidsynth, write_midi
from .score import GENRES, TONICS, Song, save_json
from .train import load_weights


def options():
    p = argparse.ArgumentParser(description="从提示词或分段歌词生成 BACH 双声部乐谱和完整演唱")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--prompt")
    group.add_argument("--song", type=Path)
    group.add_argument("--record", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--reuse-writing", type=Path)
    p.add_argument("--title")
    p.add_argument("--language", choices=("Mandarin", "English"))
    p.add_argument("--genre", choices=GENRES, default="pop")
    p.add_argument("--singer", default="clear expressive female lead")
    p.add_argument("--renderer", choices=("yue2", "studio", "both"), default="yue2")
    p.add_argument("--voice", type=Path, default=Path("runs/voices/lantern"))
    p.add_argument("--octave", type=int, choices=(-2, -1, 0, 1), default=0)
    p.add_argument("--predict-boundary", action="store_true")
    p.add_argument("--joint-characters", action="store_true")
    p.add_argument("--open-form", action="store_true")
    p.add_argument("--word-phrasing", action="store_true")
    p.add_argument("--fast", action=argparse.BooleanOptionalAction)
    p.add_argument("--bpm", type=int, default=96)
    p.add_argument("--tonic", choices=TONICS, default="D")
    p.add_argument("--minor", action="store_true")
    p.add_argument("--soundfont", type=Path, default=Path("/usr/share/sounds/sf2/FluidR3_GM.sf2"))
    p.add_argument("--score-only", action="store_true")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--seed", type=int, default=7341)
    p.add_argument("--candidates", type=int, default=128)
    p.add_argument("--temperature", type=float, default=1.06)
    p.add_argument("--guidance", type=float, default=1.2)
    p.add_argument("--cfg", type=float, default=1.06)
    p.add_argument("--voice-temperature", type=float, default=.96)
    p.add_argument("--penalty", type=float, default=1.19)
    p.add_argument("--top-p", type=float, default=.95)
    p.add_argument("--max-tokens", type=int, default=8200)
    return p


def make_input(args):
    if args.song:
        return Song.load(args.song)
    from .longform import write_inputs

    lang = args.language or ("Mandarin" if re.search("[一-龥]", args.prompt) else "English")
    brief = {"prompt": args.prompt, "language": lang, "genre": args.genre, "bpm": args.bpm,
             "tonic": args.tonic, "minor": args.minor, "singer": args.singer}
    if args.title:
        brief["title"] = args.title
    reuse = args.reuse_writing
    paths = write_inputs(args.out / "writing", [brief], args.models, args.seed, reuse, (0,) if reuse else (),
                         fast=args.fast)
    return Song.load(paths[0])


def release():
    gc.collect()
    torch.cuda.empty_cache()


def write_score(args, song, dest):
    if args.device == "cpu":
        torch.set_num_threads(min(torch.get_num_threads(), 8))
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    model = load_weights(args.checkpoint, args.device, dtype).eval()
    sample = Sampling(candidates=args.candidates, temperature=args.temperature,
                      guidance=args.guidance, seed=args.seed, counterpoint=True,
                      predict_boundary=args.predict_boundary,
                      joint_characters=args.joint_characters or args.open_form or song.word_phrasing or args.fast,
                      open_form=args.open_form, fast=args.fast)
    run(model, args.checkpoint, song, dest, sample)
    return write_midi(dest)


def perform(args, dest):
    import imageio_ffmpeg
    from yue2 import YuE2Pipeline
    from .batch_render import generate

    recording = argparse.Namespace(**vars(args))
    recording.temperature = args.voice_temperature
    recording.name = "performance"
    recording.from_cache = False
    with YuE2Pipeline.from_pretrained(args.models / "YuE2-3B", vae=args.models / "YuE2-Vae",
                                     device="cuda", memory_budget_gib=52,
                                     local_files_only=True, progress=False) as pipe:
        generate(pipe, [dest], recording)
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-n", "-i",
                    str(dest / "performance" / "audio.flac"), "-c:a", "libmp3lame",
                    "-q:a", "1", str(dest / "listen.mp3")], check=True)


def independent_tracks(args, dest):
    from .studio import SAMPLE_RATE, instrument, prepare_band, sing, studio_mix

    def accompany():
        song = Song.load(dest / "song.json")
        fluidsynth(dest, args.soundfont)
        return prepare_band(dest, 2 * round(song.length * 240 / song.bpm * SAMPLE_RATE))

    with ThreadPoolExecutor(1) as pool:
        accompaniment = pool.submit(accompany)
        model = instrument(args.models / "SoulX-Singer/model.pt")
        sing(dest, dest / "studio", args.voice, model, octave=args.octave, seed=args.seed)
        del model
        release()
        band = accompaniment.result()
    studio_mix(dest, dest / "studio", band)


def record_ensemble(args, dest):
    from .mix import mix
    from .timing import follow
    from .verify_audio import audit_all

    release()
    torch.hub.set_dir(str(args.models.resolve() / "torch" / "hub"))
    begin = time.perf_counter()
    perform(args, dest)
    rendered = time.perf_counter()
    release()
    audit_all([dest], args.models / "whisper-large-v3-turbo", "performance")
    release()
    follow((dest, "performance"))
    mix(dest, args.soundfont)
    return {"singing": rendered - begin, "stems_and_mix": time.perf_counter() - rendered}


def main(argv=None, *, fast_cuda=False):
    args = options().parse_args(argv)
    if args.fast is None:
        args.fast = fast_cuda and args.device == "cuda"
    if args.record is None and args.out is None:
        raise ValueError("请为新歌曲指定 --out 目录")
    if args.reuse_writing and not args.prompt:
        raise ValueError("--reuse-writing 需要给出原始创作要求")
    if args.record is not None and (args.out or args.renderer != "yue2" or args.score_only):
        raise ValueError("--record 需要指定已有乐谱目录，并使用 --renderer yue2")
    if args.checkpoint is None:
        args.checkpoint = args.models / "BACH" / ("model.safetensors" if args.open_form else "stages/duet.safetensors")
    if args.device == "cpu" and (args.prompt or not args.score_only or args.fast):
        raise ValueError("CPU 支持 --song 和 --score-only 配合使用。生成歌词或演唱需要 CUDA。")
    if args.device == "cuda" and not torch.cuda.is_bf16_supported():
        raise RuntimeError("请使用支持 BF16 的 CUDA 设备")
    if args.record is None and not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    if not args.score_only and not args.soundfont.is_file():
        raise FileNotFoundError(args.soundfont)
    if not args.score_only and args.renderer in ("studio", "both"):
        for file in (args.models / "SoulX-Singer/model.pt", args.voice / "reference.flac",
                     args.voice / "reference.json"):
            if not file.is_file():
                raise FileNotFoundError(file)
    if not args.score_only and args.renderer in ("yue2", "both"):
        for folder in ("YuE2-3B", "YuE2-Vae", "whisper-large-v3-turbo"):
            weights = args.models / folder / "model.safetensors"
            if not weights.is_file():
                raise FileNotFoundError(weights)
    if args.record is not None:
        from .check import check_score

        check_score(args.record)
        for name in ("performance", "performance_semantic", "listen.mp3", "remix", "performance_stems"):
            if (args.record / name).exists():
                raise FileExistsError(args.record / name)
        info = record_ensemble(args, args.record)
        save_json(args.record / "recording.json", info)
        print(args.record, info, flush=True)
        return
    args.out.mkdir(parents=True)
    settings = {k: v.as_posix() if isinstance(v, Path) else v for k, v in vars(args).items()}
    save_json(args.out / "run.json", settings)
    started = time.perf_counter()
    dest = args.out / "song"
    song = make_input(args)
    if args.word_phrasing:
        song = replace(song, word_phrasing=True)
    written = time.perf_counter()
    if args.device == "cuda":
        release()
    duration = write_score(args, song, dest)
    scored = time.perf_counter()
    times = {"writing": written - started, "score_and_midi": scored - written,
             "score_duration": duration}
    if not args.score_only:
        release()
        if args.renderer in ("studio", "both"):
            independent_tracks(args, dest)
            times["studio_tracks_and_mix"] = time.perf_counter() - scored
            times["studio_ready"] = time.perf_counter() - started
        else:
            fluidsynth(dest, args.soundfont)
            times["accompaniment"] = time.perf_counter() - scored
    if not args.score_only and args.renderer in ("yue2", "both"):
        times.update(record_ensemble(args, dest))
    times["total"] = time.perf_counter() - started
    save_json(args.out / "timing.json", times)
    print(dest, song.title, times, flush=True)


if __name__ == "__main__":
    main()
