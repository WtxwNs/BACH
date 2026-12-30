import argparse
from dataclasses import asdict
import os
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import xgrammar as xgr
from xgrammar.contrib.hf import LogitsProcessor

from .lyrics import STYLES
from .prosody import schedule
from .score import GENRES, TONICS, Section, Song, read_json, save_json


Line = Annotated[str, Field(min_length=3, max_length=70)]


class WindowsGrammar(LogitsProcessor):
    def __call__(self, input_ids, scores):
        # Windows 使用 XGrammar 的原生 CPU 实现，只传输当前词表的分数。
        return super().__call__(input_ids, scores.cpu()).to(scores.device)


class Text(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = Field(min_length=1, max_length=55)
    tags: str = Field(min_length=8, max_length=150)
    verse1: list[Line] = Field(min_length=6, max_length=6)
    prechorus: list[Line] = Field(min_length=2, max_length=2)
    chorus: list[Line] = Field(min_length=4, max_length=4)
    verse2: list[Line] = Field(min_length=6, max_length=6)
    bridge: list[Line] = Field(min_length=4, max_length=4)


def instruction(brief):
    context = f'{brief["genre"]}, {brief["bpm"]} BPM, {brief["singer"]}'
    title = brief.get("title")
    if brief["language"] == "Mandarin":
        title_rule = f"歌名为《{title}》。" if title else "选一句容易记住的短句作为歌名。"
        return [
            {"role": "system", "content": "你是中文作词人。写一首原创普通话歌曲，用人物动作和对话讲故事。"
             "只输出一个 JSON 对象。歌词使用汉字，行尾不加标点，禁止英文、拼音和外语翻译。"},
            {"role": "user", "content": (
                f'{brief["prompt"]}\n音乐风格为 {context}。{title_rule}'
                "按顺序填写以下字段。title 为歌名。tags 为英文的情绪、乐器和人声音色标签，用逗号隔开。"
                "verse1 为六行主歌，用能看见的场景和动作开头。prechorus 为两行，情绪逐渐升高。"
                "chorus 为四行副歌，第一行必须包含歌名，第二和第四行押韵。"
                "verse2 为六行主歌，把故事往前推进。bridge 为四行，写一句不曾说过的心里话。"
                "这五段都用字符串数组，数组中的每个元素是一行歌词，每行六到十个汉字。每行都要有新内容。"
            )},
        ]
    title_rule = f"Title the song {title}." if title else "Pick a short, memorable title."
    return [
        {"role": "system", "content": "Write an original English song. Never quote another song. "
         "Return only a JSON object. Use everyday words, physical details and natural spoken rhythm."},
        {"role": "user", "content": (
            f'{brief["prompt"]}\nStyle: {context}. {title_rule} '
            "Return fields in this order. title is a string. tags is one comma-separated English string "
            "describing the mood, instruments, vocal tone and mix. The remaining fields are arrays of lyric lines. "
            "verse1 has six lines showing a concrete scene. prechorus has two lines that build tension. "
            "chorus has four short hook lines, including the exact title in line one. Rhyme lines two and four. "
            "verse2 has six lines that move the story forward. bridge has four lines that reveal something new. "
            "Each line must be different. Use six to ten syllables per line. Avoid digits, invented words, "
            "proper names, headings, directions, and abbreviations. Keep it easy to sing."
        )},
    ]


def structure(text, brief):
    pre = Section("pre-chorus", tuple(text.prechorus))
    hook = Section("chorus", tuple(text.chorus))
    if len(set(hook.lines)) < 3 or len(set(text.verse1 + text.verse2)) < 10:
        raise ValueError("歌词有过多重复句")
    sections = (Section("intro", bars=4), Section("verse", tuple(text.verse1)), pre, hook,
                Section("verse", tuple(text.verse2)), pre, hook, Section("interlude", bars=8),
                Section("bridge", tuple(text.bridge)), hook, Section("outro", bars=4))
    style = (f'{brief["language"]}, {STYLES[brief["genre"]]}, {brief["singer"]}, {text.tags}, '
             f'{brief["bpm"]} BPM, 4/4, {"minor" if brief["minor"] else "major"} key, clear pronunciation')
    song = Song(text.title, style, brief["genre"], brief["bpm"], brief["tonic"], brief["minor"], sections)
    schedule(song)
    return song


def load_author(directory):
    model_path = Path(directory) / "Qwen3-4B-Instruct-2507"
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": "cuda"},
    ).eval()
    vocabulary = xgr.TokenizerInfo.from_huggingface(tokenizer, vocab_size=model.config.vocab_size)
    grammar = xgr.GrammarCompiler(vocabulary).compile_json_schema(Text, max_whitespace_cnt=6)
    return tokenizer, model, grammar


def generate_text(inputs, components, fast=False):
    tokenizer, model, grammar = components
    prompts = [tokenizer.apply_chat_template(instruction(b), tokenize=False, add_generation_prompt=True)
               for b in inputs]
    batch = tokenizer(prompts, padding=True, return_tensors="pt").to("cuda")
    processor = WindowsGrammar if os.name == "nt" else LogitsProcessor
    if fast:
        from .writing_graph import decode

        generated, finished = decode(model, batch, processor(grammar), tokenizer)
        return tokenizer.batch_decode(generated, skip_special_tokens=True), finished
    with torch.inference_mode():
        out = model.generate(**batch, logits_processor=[processor(grammar)], max_new_tokens=780,
                             do_sample=True, top_k=35, top_p=.92, temperature=.77, repetition_penalty=1.04,
                             pad_token_id=tokenizer.pad_token_id)
    generated = out[:, batch.input_ids.shape[1]:]
    return (tokenizer.batch_decode(generated, skip_special_tokens=True),
            generated.eq(tokenizer.eos_token_id).any(dim=1).tolist())


def author(inputs, directory, seed, fast=False):
    components = load_author(directory)
    torch.manual_seed(seed)
    answers, finished = generate_text(inputs, components, fast)
    if not all(finished):
        raise ValueError("作词结果超过字符预算")
    return answers


def write_inputs(out, inputs, models, seed, reuse=None, indices=(), fast=False):
    if not inputs:
        raise ValueError("请输入创作要求")
    out.mkdir(parents=True)
    requests = []
    for item in inputs:
        if item["genre"] not in GENRES or item["tonic"] not in TONICS:
            raise ValueError(item)
        requests.append({"brief": item, "messages": instruction(item)})
    save_json(out / "requests.json", {"seed": seed, "inputs": requests, "schema": Text.model_json_schema(),
              "reused": list(indices), "fast": fast})
    raw = [None] * len(inputs)
    if reuse:
        previous = read_json(reuse / "requests.json")
        responses = read_json(reuse / "responses.json")
        for i in indices:
            if requests[i] != previous["inputs"][i]:
                raise ValueError(i)
            Text.model_validate_json(responses[i])
            raw[i] = responses[i]
    pending = [i for i, item in enumerate(raw) if item is None]
    if pending:
        answers = author([inputs[i] for i in pending], models, seed, fast)
        for i, reply in zip(pending, answers, strict=True):
            raw[i] = reply
    save_json(out / "responses.json", raw)
    paths = []
    for i, (brief, reply) in enumerate(zip(inputs, raw, strict=True)):
        song = structure(Text.model_validate_json(reply), brief)
        path = out / f"song_{i:02d}.json"
        save_json(path, asdict(song))
        paths.append(path)
        print(path, song.title, song.length, flush=True)
    return paths


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--requests", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--models", type=Path, default=Path("models"))
    p.add_argument("--seed", default=7341, type=int)
    p.add_argument("--reuse", type=Path)
    p.add_argument("--indices", type=int, nargs="*", default=[])
    p.add_argument("--fast", action="store_true")
    args = p.parse_args()
    write_inputs(args.out, read_json(args.requests), args.models, args.seed, args.reuse, args.indices, args.fast)


if __name__ == "__main__":
    main()
