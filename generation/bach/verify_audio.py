import argparse
import math
from pathlib import Path
import re
import time

import numpy as np
from opencc import OpenCC
from rapidfuzz.distance import LCSseq
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from .score import Song, save_json


@torch.inference_mode()
def separate(model, audio, sr, rate):
    # 在原始时间坐标上保存人声和剩余伴奏，交叠区域使用互补的余弦窗。
    samples = torchaudio.functional.resample(audio, sr, rate)
    reference = samples.mean(dim=0)
    std, mean = torch.std_mean(reference)
    if not std > 1e-6:
        raise ValueError("录音电平过低")
    norm = (samples - mean) / std
    n = samples.size(1)
    size, hop = rate * 10, rate * 8
    count = max(1, math.ceil((n - size) / hop) + 1)
    target = (count - 1) * hop + size
    chunks = F.pad(norm, (0, target - n)).unfold(-1, size, hop).transpose(0, 1)
    taper = torch.hann_window(2 * (size - hop), periodic=True)
    separated = torch.zeros(2, target, dtype=torch.float32)
    channel = model.sources.index("vocals")
    for start in range(0, count, 4):
        out = model(chunks[start:start + 4].contiguous().cuda())[:, channel].cpu() * std
        for i, part in enumerate(out, start):
            if i:
                part[:, :size - hop] *= taper[:size - hop]
            if i + 1 < count:
                part[:, hop:] *= taper[size - hop:]
            separated[:, i * hop:i * hop + size] += part
    return torchaudio.functional.resample(separated[:, :n], rate, sr)[:, :audio.size(1)]


def segments(wave, sr):
    n = wave.numel()
    start = 0
    result = []
    while n - start > 28 * sr:
        a = start + 18 * sr
        b = start + 27 * sr
        rms = wave[a:b].unfold(0, sr // 3, sr // 20).square().mean(dim=1).sqrt()
        end = a + int(rms.argmin()) * (sr // 20) + sr // 6
        result.append((start, end))
        start = end
    if start < n:
        result.append((start, n))
    return result


@torch.inference_mode()
def transcribe(model, processor, vocal, sr, language):
    mono = torchaudio.functional.resample(vocal.mean(0), sr, 16000)
    times = segments(mono, 16000)
    audio = [mono[a:b].numpy() for a, b in times]
    batch = processor(audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    tokens = model.generate(input_features=batch.input_features.to("cuda", dtype=torch.float16),
                            attention_mask=batch.attention_mask.cuda(),
                            language=language, task="transcribe", num_beams=3, max_new_tokens=170,
                            condition_on_prev_tokens=False)
    text = processor.batch_decode(tokens, skip_special_tokens=True)
    return [{"start": round(a / 16000, 3), "end": round(b / 16000, 3), "text": s.strip()}
            for (a, b), s in zip(times, text, strict=True)]


def units(text, language):
    if language == "zh":
        return re.findall(r"[\u3400-\u9fff]", OpenCC("t2s").convert(text))
    return re.findall(r"[a-z]+", text.lower())


def audit(root, splitter, rate, model, processor, name):
    t0 = time.perf_counter()
    song = Song.load(root / "song.json")
    path = root / name / "audio.flac"
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = torch.from_numpy(data.T.copy())
    if sr != 48000 or audio.shape[0] != 2 or not torch.isfinite(audio).all():
        raise ValueError(path)
    dest = root / f"{name}_stems"
    dest.mkdir(exist_ok=True)
    vf, af = dest / "vocals.flac", dest / "instruments.flac"
    if vf.exists() and af.exists():
        v, sample_rate = sf.read(vf, dtype="float32", always_2d=True)
        if sample_rate != sr or v.shape != data.shape:
            raise ValueError(vf)
        vocals = torch.from_numpy(v.T.copy())
    else:
        vocals = separate(splitter, audio, sr, rate)
        accompaniment = audio - vocals
        if not torch.isfinite(vocals).all() or vocals.square().mean() < 1e-7:
            raise ValueError("无法提取有效人声")
        for filename, source in ((vf, vocals), (af, accompaniment)):
            sf.write(filename, source.T.numpy(), sr, subtype="PCM_24")
    language = "zh" if "mandarin" in song.style.lower() else "en"
    recognized = transcribe(model, processor, vocals, sr, language)
    text = " ".join(s["text"] for s in recognized)
    reference = " ".join(line for part in song.sections for line in part.lines)
    original, actual = units(reference, language), units(text, language)
    match = LCSseq.similarity(original, actual)
    summary = {"language": language, "seconds": len(data) / sr, "measurements_from": name,
               "transcription": recognized, "reference_units": len(original),
               "recognized_units": len(actual), "ordered_matches": match,
               "reference_coverage": match / len(original), "elapsed": time.perf_counter() - t0}
    save_json(dest / "speech_check.json", summary)
    print(root, round(summary["seconds"], 2), round(summary["reference_coverage"], 3),
          round(summary["elapsed"], 2), flush=True)
    print(text, flush=True)


def audit_all(roots, asr, name):
    bundle = torchaudio.pipelines.HDEMUCS_HIGH_MUSDB_PLUS
    splitter = bundle.get_model().eval().cuda()
    processor = WhisperProcessor.from_pretrained(asr, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        asr, local_files_only=True, dtype=torch.float16, attn_implementation="sdpa"
    ).eval().cuda()
    for root in roots:
        audit(root, splitter, bundle.sample_rate, model, processor, name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("roots", type=Path, nargs="+")
    p.add_argument("--asr", type=Path, default=Path("models/whisper-large-v3-turbo"))
    p.add_argument("--name", default="performance")
    args = p.parse_args()
    audit_all(args.roots, args.asr, args.name)


if __name__ == "__main__":
    main()
