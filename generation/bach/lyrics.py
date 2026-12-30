import argparse
from dataclasses import asdict
import json
from pathlib import Path
import random
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .material import RANGES
from .prosody import WORD, LEXICON, dictionary, syllables, schedule
from .score import Section, Song, GENRES, save_json, read_json


SCENES = (
    "the ticket seller locking a small cinema", "a last ferry in the fog", "a power cut during supper",
    "a tailor taking in a wedding dress", "an old tape in a car stereo", "an empty school pool",
    "a paper plane under a kitchen table", "a bridge lighting up at dusk", "a bowling alley on payday",
    "a taxi driver near a harbor", "a passport full of stamps", "the first frost on a garage door",
    "waiting for a storm on a roof", "a card written in blue ink", "a neighbor learning piano",
    "a violin case full of receipts", "a highway seen from a diner", "the red seats of a bus",
    "a house key in a jar", "a street market packing up", "a secondhand winter coat",
    "a hand built kite", "a church bell heard from a beach", "a long shift in a bakery",
    "moths around a street lamp", "an empty dance floor", "a coat on a bicycle", "a small town motel",
    "a photograph drying over a bath", "a light behind a curtain", "a blue bowl full of peaches",
    "a station clock that runs fast", "a broken front gate", "a van full of boxes", "a back seat map",
    "a street painted for a parade", "a garden growing through a fence", "rain on a skylight",
    "a room above a repair shop", "the first train out of a city", "two cups of coffee on a windowsill",
    "a factory whistle across town", "a hotel key left on the stairs", "a lighthouse seen from a train",
    "a coin lost in a washing machine", "a row of boots by the door", "a message on a bathroom mirror",
    "riding a bike past an orchard", "an unfinished game of cards", "a book returned late",
    "a river rising near the old road", "wax on a birthday cake", "a piano waiting on a curb",
    "a rope swing above a creek", "two people carrying a sofa", "a friend teaching me to drive",
    "a broken radio tower", "the smell of paint in a new room", "a clock radio at dawn",
    "a street sign with the wrong name", "a calendar pinned to a wall", "a small crowd at a wedding",
)
TURNS = (
    "admitting I was wrong", "feeling free again", "missing a younger brother", "learning patience",
    "the courage to go home", "finally saying yes", "rebuilding a friendship", "leaving a lifetime job",
    "a playful dare that turns serious", "a second chance at love", "staying up to talk all night",
    "a promise between sisters", "celebrating a tiny victory", "finding the nerve to leave",
    "a parent's quiet pride", "remembering a first date", "starting a band", "making peace with time",
    "giving up a bad habit", "learning to live alone", "taking a risk with a stranger",
    "a friendship surviving a move", "falling in love too late", "coming back after years away",
    "a joke that gets us through grief", "one summer before growing up", "wanting someone to stay",
    "giving back a borrowed dream", "a reunion after a long winter", "missing the chance to apologize",
)
STYLES = {
    "pop": "melodic pop, warm bass, crisp backbeat, layered guitars",
    "rock": "alternative rock, live drum kit, overdriven guitar, wide chorus",
    "folk": "indie folk, fingerpicked acoustic guitar, upright bass, hand percussion",
    "soul": "neo soul, electric piano, syncopated bass, soft drums",
    "electronic": "synth pop, resonant analog synths, pulsing bass, electronic drums",
    "ballad": "cinematic pop ballad, felt piano, strings, gradual build",
    "country": "modern country, flatpicked guitar, pedal steel, steady live drums",
    "funk": "funk pop, tight rhythm guitar, slap bass, warm brass accents",
}


def briefs(count, seed, request, genre, language, start=0):
    rng = random.Random(seed)
    combinations = [(s, t, g) for s in SCENES for t in TURNS for g in GENRES]
    if genre:
        combinations = [c for c in combinations if c[2] == genre]
    keys = rng.sample(combinations, count + start)
    for index, (scene, turn, g) in enumerate(keys):
        topic = request or f"Begin with {scene}. Bring the story around to {turn}."
        singer = rng.choice(("warm male lead", "clear female lead", "intimate female lead",
                             "expressive male lead"))
        bpm = rng.randint(*RANGES[g])
        key = rng.choice(("C", "D", "Eb", "F", "G", "Ab", "A", "Bb"))
        minor = rng.random() < .38
        lang = language if language != "mixed" else ("Mandarin" if index % 6 == 4 else "English")
        if index >= start:
            yield dict(index=index, prompt=topic, genre=g, bpm=bpm, tonic=key, minor=minor,
                       singer=singer, language=lang)


def messages(brief):
    lang = brief["language"]
    if lang == "Mandarin":
        name = "请自拟歌名。"
        if "title" in brief:
            name = f'歌名为《{brief["title"]}》，副歌以完整歌名开头。'
        return [
            {"role": "system", "content": "你是中文作词人。创作原创歌词，使用自然的普通话，写具体动作和能听到的声音。"},
            {"role": "user", "content": (
                f'{brief["prompt"]} 歌曲风格为 {brief["genre"]}，每分钟 {brief["bpm"]} 拍。{name}'
                "第一行仅输出歌名，去掉书名号。第二行用英文列出情绪、乐器和演唱音色。"
                "第二行结束后，所有文字都必须使用汉字。依次写主歌、副歌、第二段主歌，每段恰好四行，段落间空一行。"
                "每行六至十个汉字。副歌四行各不相同，第二段主歌推进故事。禁止添加段落名称、序号、拼音、翻译或解释。"
            )},
        ]
    length = "6 to 10 English syllables" if lang == "English" else "6 to 10 Chinese characters"
    extra = ""
    if "title" in brief:
        extra = (f"Use this exact title: {brief['title']}. Begin the chorus with these words. "
                 "Keep the lines short. Each verse must advance the story. "
                 "No comments before the title or after line fourteen. Keep line two in English. ")
    return [
        {"role": "system", "content": "Write original song lyrics. Never quote another song. "
         "Use specific physical details, natural speech and a singable refrain. Return plain lines only."},
        {"role": "user", "content": (
            f"Write a {lang} {brief['genre']} song at {brief['bpm']} bpm. {brief['prompt']}\n"
            f"{extra}"
            "Output the title on line one. On line two put three music production tags "
            "in English separated by commas (mood, instrument, vocal texture).\n"
            "Then write three four-line stanzas in order: verse one, catchy chorus including "
            "the title and three other distinct lines, verse two with a new detail. "
            "Each stanza has four different lines. Separate stanzas with a blank line. Use "
            f"{length} per lyric line. No labels, headings, numbering, digits, quotes, "
            "explanations or markup. Use familiar words, no names or invented words."
        )},
    ]


def eligible_line(line, lang):
    words = WORD.findall(line)
    if not words or any(x in line for x in "[]#*:()") or any(w.isdigit() for w in words):
        return False
    if lang == "English":
        for word in words:
            token = word.lower().replace("’", "'")
            if token not in LEXICON and token not in dictionary():
                return False
            if token not in LEXICON and not any(ph[-1].isdigit() for ph in dictionary()[token][0]):
                return False
    elif any(not "\u3400" <= word[0] <= "\u9fff" for word in words):
        return False
    return 3 <= len(syllables(line)) <= 14


def organize(brief, response):
    headings = re.compile(r"\s*[\[（(]?(?:(?:verse|chorus|bridge)\s*(?:one|two|[12])?|主歌[一二]?|副歌|桥段)[)）\]]?[:：]?\s*", re.I)
    response = "\n".join(s for s in response.splitlines() if not headings.fullmatch(s))
    lines = [s.strip() for s in response.splitlines() if s.strip()]
    if len(lines) < 14 or len(lines[0]) > 70 or len(lines[1]) > 180:
        return None
    title, tags, *words = lines
    stanzas = [tuple(t.strip() for t in s.splitlines() if t.strip())
               for s in re.split(r"\n[ \t]*\n", response.strip())]
    if len(stanzas) >= 4 and len(stanzas[0]) == 2 and len(stanzas[1]) == len(stanzas[3]) == 4:
        verse, hook, second = stanzas[1:4]
        bridge = next((s for s in stanzas[4:] if len(s) == 4 and len(set(s) - set(hook)) >= 3), ())
    elif len(words) % 4 == 0:
        verse, hook, second = (tuple(words[k:k + 4]) for k in (0, 4, 8))
        bridge = tuple(words[12:16]) if len(set(words[12:16]) - set(hook)) >= 3 else ()
    else:
        return None
    if len(hook) not in (2, 3, 4) or len(set(hook)) < 2 or len(set(verse + second)) < 6:
        return None
    words = verse + hook + second + bridge
    if any(line.casefold() == tags.casefold() for line in words):
        return None
    if "title" in brief and brief["title"].casefold() not in " ".join(hook).casefold():
        return None
    lang = brief["language"]
    if not all(eligible_line(line, lang) for line in words):
        return None
    if len(set(words)) < 9:
        return None
    chorus = Section("chorus", hook)
    middle = (Section("bridge", bridge),) if bridge else (Section("interlude", bars=4),)
    sections = (Section("intro", bars=4), Section("verse", verse), chorus, Section("verse", second),
                chorus, *middle, chorus, Section("outro", bars=4))
    style = (f'{lang}, {STYLES[brief["genre"]]}, {brief["singer"]}, {tags}, '
             f'{brief["bpm"]} BPM, 4/4, {"minor" if brief["minor"] else "major"} key')
    song = Song(title, style, brief["genre"], brief["bpm"], brief["tonic"], brief["minor"], sections)
    schedule(song)
    return song


def tagged_stanzas(brief, response):
    # 中文作词模型有时为每项风格单独换行。保留完整的段落与标签。
    rows = [s.strip() for s in response.splitlines() if s.strip()]
    if len(rows) < 14:
        return None
    i = 1
    while i < min(len(rows), 6) and (any(mark in rows[i] for mark in ("：", ":"))
                                    or re.search("[a-zA-Z]", rows[i])):
        i += 1
    if i <= 1 or len(rows) - i < 12:
        return None
    title, tags = rows[0], ", ".join(rows[1:i])
    labels = re.compile(r"[【(（\[]?(副歌|主歌|桥段|间奏|尾声|尾奏|前奏|过渡|尾段|情绪|引子|副歌重复)[一二三四]?[】)）\]]?")
    lines = [line for line in rows[i:] if not labels.fullmatch(line)]
    groups = [lines[j:j + 4] for j in range(0, len(lines) - 3, 4)]
    if len(groups) < 3:
        return None
    middle = next((part for part in groups[3:] if len(set(part) - set(groups[1])) >= 3
                   and all(eligible_line(line, brief["language"]) for line in part)), [])
    return organize(brief, "\n".join([title, tags, *groups[0], *groups[1], *groups[2], *middle]))


@torch.inference_mode()
def write_songs(args):
    args.out.mkdir(parents=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
        device_map={"": "cuda"},
    ).eval()
    torch.manual_seed(args.seed)
    if args.requests:
        inputs = [dict(index=args.start + i, **row) for i, row in enumerate(read_json(args.requests))
                  if not args.only_language or args.only_language == row["language"]]
    else:
        inputs = list(briefs(args.count, args.seed, args.prompt, args.genre, args.language, args.start))
    t0 = time.perf_counter()
    used = set()
    with (args.out / "samples.jsonl").open("x", encoding="utf8") as log:
        for start in range(0, len(inputs), args.batch):
            jobs = inputs[start:start + args.batch]
            texts = [tokenizer.apply_chat_template(messages(b), tokenize=False, add_generation_prompt=True)
                     for b in jobs]
            batch = tokenizer(texts, padding=True, return_tensors="pt").to("cuda")
            tokens = model.generate(**batch, max_new_tokens=245, do_sample=True, temperature=.83,
                                    top_p=.93, top_k=40, repetition_penalty=1.065,
                                    pad_token_id=tokenizer.pad_token_id)
            replies = tokenizer.batch_decode(tokens[:, batch.input_ids.shape[1]:], skip_special_tokens=True)
            for job, reply in zip(jobs, replies, strict=True):
                song = organize(job, reply)
                accept = song is not None and song.lyrics not in used
                if accept:
                    used.add(song.lyrics)
                    save_json(args.out / f"song_{job['index']:05d}.json", asdict(song))
                log.write(json.dumps({"input": job, "output": reply, "accepted": accept},
                                     ensure_ascii=False) + "\n")
            log.flush()
            print(start + len(jobs), len(used), round(time.perf_counter() - t0, 2),
                  round(torch.cuda.max_memory_allocated() / 2**30, 2), flush=True)
    if not used:
        raise ValueError("没有符合指定段落结构的歌词")


def reformat(args):
    args.out.mkdir(parents=True)
    accepted = set()
    with (args.out / "samples.jsonl").open("x", encoding="utf8") as log:
        for line in args.responses.read_text(encoding="utf8").splitlines():
            item = json.loads(line)
            song = organize(item["input"], item["output"])
            if args.expand_chinese and not item["accepted"] and item["input"]["language"] == "Mandarin":
                song = tagged_stanzas(item["input"], item["output"])
            item["accepted"] = song is not None and song.lyrics not in accepted
            if item["accepted"]:
                accepted.add(song.lyrics)
                save_json(args.out / f"song_{item['input']['index']:05d}.json", asdict(song))
            log.write(json.dumps(item, ensure_ascii=False) + "\n")
    if not accepted:
        raise ValueError(args.responses)
    print(len(accepted), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("models/Qwen3-4B-Instruct-2507"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--seed", type=int, default=7341)
    p.add_argument("--prompt")
    p.add_argument("--requests", type=Path)
    p.add_argument("--only-language", choices=("English", "Mandarin"))
    p.add_argument("--responses", type=Path)
    p.add_argument("--expand-chinese", action="store_true")
    p.add_argument("--language", choices=("English", "Mandarin", "mixed"), default="English")
    p.add_argument("--genre", choices=GENRES)
    args = p.parse_args()
    if args.responses:
        reformat(args)
    else:
        write_songs(args)


if __name__ == "__main__":
    main()
