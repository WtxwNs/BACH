import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess
import tempfile
import time

import imageio_ffmpeg
import mido
import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy import signal

from .score import read_json, save_json


RATE = 48000
FONT = Path("/usr/share/sounds/sf2/FluidR3_GM.sf2")


def performance_midi(source, path, grid):
    midi = mido.MidiFile(str(source), charset="utf-8")
    tpq = midi.ticks_per_beat
    times = np.asarray(grid["beats"], dtype=np.float64)
    tempo = np.rint(np.diff(times) * 1e6).astype(int)
    if grid["concert_shift"] != 0:
        raise ValueError("演唱的调性和原始乐谱不一致")
    if min(tempo) < 200000 or max(tempo) > 2000000:
        raise ValueError(tempo)
    events, tick = [], 0
    for msg in midi.tracks[0]:
        tick += msg.time
        if msg.type != "set_tempo":
            events.append((tick, msg))
    if tick != len(tempo) * tpq:
        raise ValueError((tick, len(tempo), tpq))
    for k, length in enumerate(tempo):
        events.append((k * tpq, mido.MetaMessage("set_tempo", tempo=int(length))))
    marker = mido.MidiTrack()
    prev = 0
    for tick, message in sorted(events, key=lambda e: e[0]):
        marker.append(message.copy(time=tick - prev))
        prev = tick
    midi.tracks[0] = marker
    midi.save(str(path))
    check = mido.MidiFile(str(path), charset="utf-8")
    if abs(check.length - (times[-1] - times[0])) > .001:
        raise ValueError(check.length)
    return int(round(RATE * (times[0] - .012)))


def highpass(data, freq):
    sos = signal.butter(2, freq, "highpass", fs=RATE, output="sos")
    return signal.sosfilt(sos, data, axis=0).astype(np.float32)


def decay(backing, samples):
    # 保留尾音与混响。将伴奏超过演唱时间的部分限制在两秒半以内。
    release = samples + round(2.5 * RATE)
    if len(backing) > release:
        backing = backing[:release].copy()
        fade = RATE // 2
        backing[-fade:] *= np.cos(np.linspace(0., np.pi / 2, fade))[:, None] ** 2
    return backing


def normalized(data, level, peak_db):
    meter = pyln.Meter(RATE)
    loudness = float(meter.integrated_loudness(data))
    peak = float(np.abs(data).max())
    if not np.isfinite(loudness) or peak < .001:
        raise ValueError((loudness, peak))
    gain = min(10 ** ((level - loudness) / 20), 10 ** (peak_db / 20) / peak)
    return data * gain, loudness, gain


def midi_sound(midi, soundfont, output, offset):
    subprocess.run(["fluidsynth", "-ni", "-q", "-T", "wav", "-O", "float", "-r", str(RATE),
                    "-g", "0.64", "-F", str(output), str(soundfont), str(midi)], check=True)
    rendered, sr = sf.read(output, always_2d=True, dtype="float32")
    if sr != RATE or rendered.shape[1] != 2:
        raise ValueError((sr, rendered.shape))
    if offset > 0:
        rendered = np.pad(rendered, ((offset, 0), (0, 0)))
    else:
        rendered = rendered[-offset:]
    return highpass(rendered, 32)


def master(data, dest, work):
    wav = work / "premix.wav"
    sf.write(wav, data, RATE, subtype="FLOAT")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    filters = ("aresample=192000,alimiter=limit=0.82:attack=5:release=80:level=0:latency=1,"
               f"aresample={RATE},asplit=2[master][preview]")
    subprocess.run([ffmpeg, "-v", "error", "-n", "-i", str(wav), "-filter_complex", filters,
                    "-map", "[master]", "-sample_fmt", "s32", str(dest / "mix.flac"),
                    "-map", "[preview]", "-c:a", "libmp3lame", "-q:a", "1",
                    str(dest / "listen.mp3")], check=True)
    out, rate = sf.read(dest / "mix.flac", dtype="float32", always_2d=True)
    if rate != RATE or abs(len(out) - len(data)) > 2 or not np.isfinite(out).all():
        raise ValueError((rate, out.shape, data.shape))
    loudness = float(pyln.Meter(rate).integrated_loudness(out))
    peak = float(np.abs(out).max())
    if peak >= .999 or not -24 < loudness < -10:
        raise ValueError((loudness, peak))
    return {"lufs": round(loudness, 3), "pcm_peak": peak, "seconds": len(out) / rate}


def mix(root, soundfont=FONT, name="performance", source=None, dest_name="remix"):
    start = time.perf_counter()
    source = root if source is None else source
    grid = read_json(source / (name + "_grid.json"))
    dest = root / dest_name
    if dest.exists():
        raise FileExistsError(dest)
    scratch = Path(".work/audio")
    scratch.mkdir(exist_ok=True, parents=True)
    vocals, rate = sf.read(source / (name + "_stems") / "vocals.flac",
                           always_2d=True, dtype="float32")
    if rate != RATE or vocals.shape[1] != 2:
        raise ValueError((rate, vocals.shape))
    with tempfile.TemporaryDirectory(dir=scratch) as directory:
        work = Path(directory)
        offset = performance_midi(root / "backing.mid", work / "backing.mid", grid)
        backing = midi_sound(work / "backing.mid", soundfont, work / "backing.wav", offset)
        # 保留人声的全部时间细节。MIDI 的逐拍速度跟随演唱，伴奏末尾保留音色自然衰减。
        backing, b_lufs, b_gain = normalized(decay(backing, len(vocals)), -19., -1.)
        voice, v_lufs, v_gain = normalized(highpass(vocals, 68), -17.5, -1.)
        duration = max(len(voice), len(backing))
        summed = np.zeros((duration, 2), np.float32)
        summed[:len(voice)] += voice
        summed[:len(backing)] += backing
        premix, _, gain = normalized(summed, -15., 4.)
        sf.write(work / "accompaniment.flac", backing, RATE, subtype="PCM_24")
        info = master(premix, work, work)
        info.update({"source": source.as_posix(), "name": name, "soundfont": soundfont.name,
                     "offset_samples": offset, "original_vocal_lufs": v_lufs, "vocal_gain": v_gain,
                     "original_backing_lufs": b_lufs, "backing_gain": b_gain, "mix_gain": gain,
                     "elapsed": time.perf_counter() - start})
        save_json(work / "mix.json", info)
        dest.mkdir()
        for filename in ("backing.mid", "accompaniment.flac", "mix.flac", "listen.mp3", "mix.json"):
            (work / filename).replace(dest / filename)
    print(root, info["seconds"], info["lufs"], round(info["elapsed"], 2), flush=True)
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roots", type=Path, nargs="+")
    p.add_argument("--soundfont", type=Path, default=FONT)
    p.add_argument("--name", default="performance")
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(mix, root, args.soundfont, args.name) for root in args.roots]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()
