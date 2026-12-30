import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import parselmouth
from scipy import ndimage, signal
import soundfile as sf

from third_party.yue2.abc_tools import parse_abc
from .score import Song, TONES, CHORDS, ROOTS, chord_name, save_json


RATE = 12000
FPS = 100
HOP = RATE // FPS


def mono(path):
    audio, rate = sf.read(path, dtype="float32", always_2d=True)
    if rate != 48000 or audio.shape[1] != 2:
        raise ValueError(path)
    return signal.resample_poly(audio.mean(1), 1, 4)


def vocal_features(audio):
    wave = parselmouth.Sound(audio, sampling_frequency=RATE)
    pitch = wave.to_pitch_ac(time_step=1 / FPS, pitch_floor=66., pitch_ceiling=820.,
                             silence_threshold=.045, voicing_threshold=.48)
    n = len(audio) // HOP
    f0 = np.zeros(n, np.float32)
    frames = np.rint(pitch.xs() * FPS).astype(int)
    f0[frames] = pitch.selected_array["frequency"]
    rms = np.sqrt((audio[:n * HOP].reshape(n, HOP) ** 2).mean(1))
    loudness = ndimage.gaussian_filter1d(rms, 3)
    weight = np.minimum(1., loudness / max(np.percentile(loudness, 76), .001))
    weight *= f0 > 0
    pitch_id = 69 + 12 * np.log2(np.maximum(1, f0) / 440)
    diff = (pitch_id[:, None] - np.arange(12) + 6) % 12 - 6
    match = np.exp(-.5 * (diff / .75) ** 2) * weight[:, None]
    match = ndimage.gaussian_filter1d(match, 3.5, axis=0)
    return match.astype(np.float32), weight, pitch_id


def instrumental_features(audio):
    # 低频谐波用于估计和弦，高频的正谱通量用于定位鼓组和拨弦的起音。
    f, _, z = signal.stft(audio, RATE, nperseg=2048, noverlap=2048 - HOP, nfft=4096)
    use = (f >= 49) & (f <= 1400)
    spectrum = np.abs(z[use])
    del z
    peaks = spectrum == ndimage.maximum_filter1d(spectrum, 5, axis=0)
    strength = np.sqrt(spectrum) * peaks
    midi = 69 + 12 * np.log2(f[use] / 440)
    distance = (midi[:, None] - np.arange(12) + 6) % 12 - 6
    basis = np.exp(-.5 * (distance / .46) ** 2).astype(np.float32)
    chroma = ndimage.gaussian_filter1d(strength.T @ basis, 3., axis=0)
    chroma /= np.maximum(np.linalg.norm(chroma, axis=1, keepdims=True), .008)
    _, _, z = signal.stft(audio, RATE, nperseg=480, noverlap=480 - HOP)
    env = np.log1p(200 * np.abs(z))
    diff = np.maximum(0, np.diff(env, axis=1, prepend=env[:, :1]))
    flux = diff.mean(0) + .36 * diff[:7].mean(0)
    flux = ndimage.gaussian_filter1d(flux, 1.)
    flux /= .003 + ndimage.gaussian_filter1d(flux, 70.)
    return chroma, np.minimum(flux, 5.)


def reference(song, abc):
    score = parse_abc(abc)
    qty = 4 * song.length
    lead = np.zeros((qty * 4, 12), np.float32)
    band = np.zeros_like(lead)
    harmony = {chord_name(i, song.tonic): i for i in range(len(CHORDS))}
    for t, symbol in score.voices["Vocal"].chords:
        idx = harmony[symbol]
        start = round(t * 4)
        for p in TONES[idx]:
            band[start:start + 16, (p + song.shift) % 12] = 1.4 if p == ROOTS[idx] else 1.
    for name, dest, amplitude in (("Vocal", lead, 1.), ("Ins", band, .68)):
        for t, p, d in score.voices[name].notes:
            dest[round(4 * t):round(4 * (t + d)), p % 12] += amplitude
    band /= np.maximum(np.linalg.norm(band, axis=1, keepdims=True), 1e-4)
    return lead.reshape(qty, 4, 12), band.reshape(qty, 4, 12)


def path(cost, bases, period):
    # 以相邻拍间距的变化为代价，求整首歌得分最高的连续拍点路径。
    n, width = cost.shape
    pad = round(period * .115)
    offsets = np.arange(-pad, pad + 1)
    rows = np.empty((n, width), np.int16)
    prev = cost[0]
    for i in range(1, n):
        delta = (bases[i] - bases[i - 1]) - offsets - period
        penalty = (.5 * (delta / (period * .042)) ** 2).astype(np.float32)
        padded = np.pad(prev, pad, constant_values=-np.inf)
        matrix = np.lib.stride_tricks.sliding_window_view(padded, 2 * pad + 1) - penalty
        index = matrix.argmax(axis=1)
        rows[i] = offsets[index]
        prev = cost[i] + np.take_along_axis(matrix, index[:, None], axis=1)[:, 0]
    k = int(prev.argmax())
    value = float(prev[k])
    selected = np.empty(n, dtype=int)
    for i in reversed(range(n)):
        selected[i] = k
        if i:
            k += rows[i, k]
    return value, selected


def estimate(song, lead, band, melody, chroma, onset, weight):
    count = len(lead)
    nominal = FPS * 60 / song.bpm
    n = min(len(melody), len(chroma), len(onset))
    observed = n / count
    if not .84 <= observed / nominal <= 1.16:
        raise ValueError((song.title, observed, nominal))
    period = np.clip(observed, .978 * nominal, 1.022 * nominal)
    centers = np.rint(np.arange(count) * period).astype(int)
    radius = round(max(5.5 * FPS, abs(observed - period) * count + 2 * FPS))
    offsets = np.arange(-radius, radius + 1)
    frames = centers[:, None] + offsets
    selection = np.clip(frames, 0, n - 1)
    anchor = (1. + .55 * (np.arange(count) % 4 == 0))[:, None]
    base = (.74 * anchor * onset[selection] - .045 * (offsets / (2.5 * FPS)) ** 2).astype(np.float32)
    base[0] -= .55 * (offsets / FPS) ** 2
    base[-1] -= .22 * ((frames[-1] + period - n) / FPS) ** 2
    base[(frames < -1.5 * FPS) | (frames > n + FPS)] = -np.inf
    melodic = np.zeros((count, len(offsets), 12), np.float32)
    harmonic = np.zeros_like(melodic)
    full = weight[:n]
    # 按小节内四个十六分音符的中心取样，同时搜索演唱整体移调。
    for k in range(4):
        ix = np.clip(frames + round(period * (.125 + k * .25)), 0, n - 1)
        silent = lead[:, k].sum(-1) == 0
        base[silent] -= .36 * full[ix[silent]]
        v = np.fft.rfft(lead[:, k], axis=-1).conj()
        a = np.fft.rfft(band[:, k], axis=-1).conj()
        melodic += np.fft.irfft(v[:, None] * np.fft.rfft(melody[ix], axis=-1), n=12, axis=-1)
        harmonic += np.fft.irfft(a[:, None] * np.fft.rfft(chroma[ix], axis=-1), n=12, axis=-1)
    melodic -= melodic.mean(-1, keepdims=True)
    harmonic -= harmonic.mean(-1, keepdims=True)
    scores = []
    for shift in range(-6, 6):
        score = base + 1.13 * melodic[:, :, shift] + 1.55 * harmonic[:, :, shift]
        value, indices = path(score, centers, period)
        scores.append((value - 3 * (shift != 0), shift, indices))
    scores.sort(key=lambda row: row[0], reverse=True)
    value, shift, indices = scores[0]
    residual = ndimage.gaussian_filter1d(offsets[indices].astype(float), .73, mode="nearest")
    times = centers + residual
    times = np.append(times, times[-1] + np.median(np.diff(times[-9:]))) / FPS
    if np.min(np.diff(times)) <= 0:
        raise ValueError(times)
    return times, shift, round((value - scores[1][0]) / count, 4)


def match_lead(lead, times, shift, f0, weight):
    ticks = np.interp(np.arange(len(f0)) / FPS, times, np.arange(len(times)) * 4, left=-1, right=-1)
    notes = lead.reshape(-1, 12)
    mask = (ticks >= 0) & (ticks < len(notes)) & (weight > .25)
    indices = ticks[mask].astype(int)
    pitches = notes[indices]
    voiced = pitches.sum(1) > 0
    diff = (f0[mask] - pitches.argmax(1) - shift + 6) % 12 - 6
    return float(np.mean(np.abs(diff[voiced]) < .85)), float(np.mean(voiced))


def follow(job):
    root, name = job
    t0 = time.perf_counter()
    song = Song.load(root / "song.json")
    stems = root / (name + "_stems")
    melody, weight, f0 = vocal_features(mono(stems / "vocals.flac"))
    chroma, onset = instrumental_features(mono(stems / "instruments.flac"))
    lead, band = reference(song, (root / "score.abc").read_text(encoding="utf8"))
    times, shift, margin = estimate(song, lead, band, melody, chroma, onset, weight)
    match, active = match_lead(lead, times, shift, f0, weight)
    summary = {"bpm": song.bpm, "concert_shift": shift, "key_margin": margin,
               "pitch_class_match": round(match, 4), "voiced_on_score": round(active, 4),
               "start": round(times[0], 4), "end": round(times[-1], 4),
               "median_bpm": round(60 / np.median(np.diff(times)), 2)}
    save_json(root / (name + "_grid.json"), {**summary, "beats": times.round(6).tolist()})
    print(root, summary, round(time.perf_counter() - t0, 2), flush=True)
    return summary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roots", nargs="+", type=Path)
    p.add_argument("--name", default="performance")
    p.add_argument("--workers", default=3, type=int)
    args = p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(follow, [(root, args.name) for root in args.roots]))


if __name__ == "__main__":
    main()
