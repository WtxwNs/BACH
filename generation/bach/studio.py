import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import tempfile
import time

from accelerate import init_empty_weights
import mido
import numpy as np
from omegaconf import OmegaConf
from pedalboard import Compressor, HighShelfFilter, PeakFilter, Pedalboard, Reverb
from scipy import signal
import soundfile as sf
import soulxsinger
from soulxsinger.models.soulxsinger import SoulXSinger
from soulxsinger.utils.data_processor import DataProcessor
import torch

from .mix import RATE, decay, highpass, master, normalized
from .score import read_json, save_json
from .singing_notes import PHONES, SAMPLE_RATE, notes, phrases, sequence, timed


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def instrument(checkpoint):
    config = OmegaConf.load(Path(soulxsinger.__file__).parent / "config/soulxsinger.yaml")
    with init_empty_weights(include_buffers=False):
        model = SoulXSinger(config)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(state["state_dict"], strict=True, assign=True)
    model.eval().half().cuda()
    model.mel.float()
    processor = DataProcessor(config.audio.hop_size, config.audio.sample_rate, str(PHONES))
    return model, processor


def reference(voice, processor):
    meta = read_json(voice / "reference.json")
    prompt = processor.process(meta)
    audio, sr = sf.read(voice / "reference.flac", dtype="float32")
    frames = prompt["mel2note"].shape[1] * processor.hop_size
    if sr != SAMPLE_RATE or audio.ndim != 1 or not 0 <= len(audio) - frames <= processor.hop_size:
        raise ValueError((voice, sr, audio.shape, frames))
    prompt["waveform"] = torch.from_numpy(audio[:frames]).unsqueeze(0).cuda()
    return prompt


def concert_midi(root, out, octave, events):
    score = mido.MidiFile(str(root / "score.mid"), charset="utf-8")
    track, = [t for t in score.tracks if t.name == "voice"]
    pitches = []
    for m in track:
        if m.type in ("note_on", "note_off"):
            m.note += 12 * octave
            if m.type == "note_on" and m.velocity:
                pitches.append(m.note)
    if pitches != [n.pitch for n in events]:
        raise ValueError("演唱音高与 MIDI 文件不一致")
    score.save(str(out))


def join_phrase(dest, wave, start, group, left, right):
    # 在相邻乐句的休止符内衔接呼吸声。音符连续时，边缘只保留短暂淡入淡出。
    first, last = group[0].start, group[-1].end
    a = max(start, first - .24, (first + left) / 2 - .008)
    b = min(start + len(wave) / SAMPLE_RATE, last + .42, (last + right) / 2 + .008)
    begin = round(start * SAMPLE_RATE)
    i = max(round(a * SAMPLE_RATE) - begin, 0)
    j = min(round(b * SAMPLE_RATE) - begin, len(wave), len(dest) - begin)
    data = wave[i:j].copy()
    if len(data) < SAMPLE_RATE * .25 or not np.isfinite(data).all() or abs(data).max() < .005:
        raise ValueError((first, last, data.shape))
    fade_in = min(len(data) // 3, round(SAMPLE_RATE * min(.06, max(.012, first - a))))
    fade_out = min(len(data) // 3, round(SAMPLE_RATE * min(.16, max(.012, b - last))))
    data[:fade_in] *= np.sin(np.linspace(0, np.pi / 2, fade_in)) ** 2
    data[-fade_out:] *= np.cos(np.linspace(0, np.pi / 2, fade_out)) ** 2
    dest[begin + i:begin + j] += data


@torch.inference_mode()
def sing(root, dest, voice, synth, octave=0, steps=32, cfg=3., seed=7341):
    started = time.perf_counter()
    if dest.exists():
        raise FileExistsError(dest)
    model, processor = synth
    torch.manual_seed(seed)
    prompt = reference(voice, processor)
    song, original = notes(root)
    beats = np.arange(song.length * 4 + 1) * (60. / song.bpm)
    events = timed(original, beats, 12 * octave)
    duration = float(beats[-1])
    vocal = np.zeros(round(duration * SAMPLE_RATE), np.float32)
    groups = list(phrases(events))
    metadata = []
    for idx, group in enumerate(groups):
        start = max(0., group[0].start - .32)
        end = group[-1].end + .48
        segment = sequence(group, start, end)
        target = processor.process(segment.copy())
        if target["mel2note"].max() >= target["phoneme"].shape[-1]:
            raise ValueError(segment["note_text"])
        wave = model.infer({"prompt": prompt, "target": target}, auto_shift=False,
                           pitch_shift=0, n_steps=steps, cfg=cfg, control="score", use_fp16=True)
        wave = wave.flatten().float().cpu().numpy()
        if abs(len(wave) - (end - start) * SAMPLE_RATE) > processor.hop_size * 2:
            raise ValueError((wave.shape, (end - start) * SAMPLE_RATE))
        left = groups[idx - 1][-1].end if idx else 0.
        right = groups[idx + 1][0].start if idx + 1 < len(groups) else duration
        join_phrase(vocal, wave, start, group, left, right)
        segment.update(section=group[0].section, first_bar=group[0].bar, last_bar=group[-1].bar)
        metadata.append(segment)
        print(root, f"{idx + 1}/{len(groups)}", round(time.perf_counter() - started, 2),
              round(float(abs(wave).max()), 3), flush=True)
    dest.mkdir(parents=True)
    concert_midi(root, dest / "performance.mid", octave, events)
    vocal *= .88 / abs(vocal).max()
    sf.write(dest / "dry.flac", vocal, SAMPLE_RATE, subtype="PCM_24")
    save_json(dest / "notes.json", metadata)
    save_json(dest / "singing.json", {
        "title": song.title, "bpm": song.bpm, "voice": voice.as_posix(),
        "reference_sha256": digest(voice / "reference.flac"), "abc_sha256": digest(root / "score.abc"),
        "backing_sha256": digest(root / "backing.mid"), "instrument": "SoulX-Singer/model.pt",
        "sample_rate": SAMPLE_RATE, "notes": len(events), "octave": octave, "steps": steps,
        "cfg": cfg, "seed": seed, "score_seconds": duration, "elapsed": time.perf_counter() - started,
    })


def effects(dry):
    voice = highpass(signal.resample_poly(dry, 2, 1), 76)
    voice, _, _ = normalized(voice, -19.5, -2.)
    chain = Pedalboard([
        PeakFilter(cutoff_frequency_hz=340, gain_db=-1.7, q=.88),
        Compressor(threshold_db=-23, ratio=2.4, attack_ms=13, release_ms=95),
        PeakFilter(cutoff_frequency_hz=3600, gain_db=1.25, q=.80),
        HighShelfFilter(cutoff_frequency_hz=7600, gain_db=1.45),
    ])
    lead = chain(voice, RATE)
    centered = np.stack((lead, lead))
    room = Reverb(room_size=.45, damping=.56, wet_level=.13, dry_level=0., width=.94)
    wet = room(centered, RATE)
    delay = round(RATE * .033)
    centered[:, delay:] += wet[:, :-delay]
    return centered.T.copy()


def prepare_band(root, samples):
    backing, rate = sf.read(root / "accompaniment.flac", always_2d=True, dtype="float32")
    if rate != RATE or backing.shape[1] != 2 or abs(samples - len(backing)) > 10 * RATE:
        raise ValueError((samples, rate, backing.shape))
    band, _, gain = normalized(highpass(decay(backing, samples), 32), -19.5, -1.)
    return band, gain, samples, digest(root / "accompaniment.flac")


def studio_mix(root, dest, prepared=None):
    raw, sample_rate = sf.read(dest / "dry.flac", dtype="float32")
    if sample_rate != SAMPLE_RATE or raw.ndim != 1:
        raise ValueError((sample_rate, raw.shape))
    if (dest / "mix.flac").exists():
        raise FileExistsError(dest / "mix.flac")
    start = time.perf_counter()
    if prepared is None:
        prepared = prepare_band(root, len(raw) * 2)
    band, b_gain, samples, signature = prepared
    if samples != len(raw) * 2:
        raise ValueError((samples, len(raw)))
    voice, _, v_gain = normalized(effects(raw), -18.4, -1.)
    total = np.zeros((max(len(voice), len(band)), 2), np.float32)
    total[:len(voice)] += voice
    total[:len(band)] += band
    total, _, gain = normalized(total, -15., 3.)
    scratch = Path(".work/audio")
    scratch.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(1) as pool, tempfile.TemporaryDirectory(dir=scratch) as work:
        vocal_file = pool.submit(sf.write, dest / "vocals.flac", voice, RATE, subtype="PCM_24")
        info = master(total, dest, Path(work))
        vocal_file.result()
    info.update(voice_gain=v_gain, band_gain=b_gain, mix_gain=gain, elapsed=time.perf_counter() - start,
                accompaniment_sha256=signature)
    save_json(dest / "mix.json", info)
    print(root, "FluidSynth", info["seconds"], info["lufs"], flush=True)


def main():
    p = argparse.ArgumentParser(description="根据人声谱合成独唱，再与 FluidSynth 伴奏混合")
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--voice", type=Path, default=Path("runs/voices/lantern"))
    p.add_argument("--model", type=Path, default=Path("models/SoulX-Singer/model.pt"))
    p.add_argument("--octave", type=int, choices=(-2, -1, 0, 1), default=0)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--cfg", type=float, default=3.)
    p.add_argument("--seed", type=int, default=7341)
    p.add_argument("--name", default="studio")
    p.add_argument("--mix-only", action="store_true")
    args = p.parse_args()
    if not args.mix_only:
        synth = instrument(args.model)
    for root in args.roots:
        dest = root / args.name
        if not args.mix_only:
            sing(root, dest, args.voice, synth, args.octave, args.steps, args.cfg, args.seed)
        studio_mix(root, dest)


if __name__ == "__main__":
    main()
