import argparse
from dataclasses import asdict, dataclass
from functools import lru_cache, partial
from pathlib import Path
import math
import time
import random

import numpy as np
import torch
import torch.nn.functional as F

from .material import rhythm
from .counterpoint import answer_patterns
from .patches import EOA, EOD, SOA, EMPTY, WIDTH, Trace, features, pairs, tag
from .prosody import schedule
from .score import (Bar, Song, CHORDS, TONES, ROOTS, MAJOR, duration_text, duration_parts, letter,
                    export_score, save_json)
from .train import load_weights


MELODY = [p for p in range(60, 80) if p % 12 in MAJOR]
LETTERS = [ord(letter(p, "C")) for p in MELODY]


@dataclass(frozen=True)
class Sampling:
    candidates: int = 96
    seed: int = 7341
    guidance: float = 1.5
    temperature: float = 1.0
    top_p: float = .93
    repetition_penalty: float = 1.1
    melodic_weight: float = .7
    reprise: bool = True
    counterpoint: bool = False
    predict_boundary: bool = False
    joint_characters: bool = False
    open_form: bool = False
    fast: bool = False

    def __post_init__(self):
        if not 4 <= self.candidates <= 512 or not 0 < self.top_p <= 1 or self.temperature <= 0:
            raise ValueError(self)
        if self.open_form and not self.joint_characters:
            raise ValueError("自动判断段落长度需要逐字符解码")
        if self.fast and not self.joint_characters:
            raise ValueError("CUDA Graph 需要逐字符解码")


@lru_cache(maxsize=32768)
def layout(times, chord, singing):
    # 只构造合法节奏。每个音高位置由字符解码器选择，延音线后沿用同一个音高。
    harmony = f'"{CHORDS[chord]}"'
    line = "" if singing else harmony
    action = [0] * len(line)
    end = 0
    for j, (onset, length) in enumerate(times, 1):
        silence = duration_text("z", onset - end)
        line += silence
        action.extend([0] * len(silence))
        for k, suffix in enumerate(duration_parts(length)):
            if k:
                line += "-"
                action.append(0)
            line += "\0" + suffix
            action.extend([-j if k else j] + [0] * len(suffix))
        end = onset + length
    line += duration_text("z", 16 - end) + "|"
    action.extend([0] * (len(line) - len(action)))
    other = (harmony if singing else "") + "z16|"
    return (line, other, action) if singing else (other, line, action)


def layouts(times, chords, singing, responses=None):
    tables = [layout(r, c, singing) for r, c in zip(times, chords, strict=True)]
    if responses is not None:
        lines = [layout(r, c, False) for r, c in zip(responses, chords, strict=True)]
        tables = [(v, line[1], seq) for (v, _, seq), line in zip(tables, lines, strict=True)]
    n = max((max(len(t[0]), len(t[1])) + WIDTH - 1) // WIDTH for t in tables)
    tokens = np.zeros((len(tables), 2, n * WIDTH), np.int64)
    actions = np.zeros((len(tables), n * WIDTH), np.int64)
    auxiliary = np.zeros_like(actions)
    sizes = np.zeros((len(tables), 2), np.int64)
    for row, (v, a, seq) in enumerate(tables):
        for i, text in enumerate((v, a)):
            tokens[row, i, :len(text)] = np.frombuffer(text.encode("ascii"), np.uint8)
            sizes[row, i] = len(text)
            for j in range((len(text) + WIDTH - 1) // WIDTH, n):
                tokens[row, i, j * WIDTH] = EMPTY[0]
        actions[row, :len(seq)] = seq
        if responses is not None:
            aux = lines[row][2]
            auxiliary[row, :len(aux)] = aux
    return tokens, actions, auxiliary, sizes


def prepare(model, trace, next_ctrl):
    tok, ctrl, _ = trace.arrays()
    ctrl = np.concatenate((ctrl[1:], np.array([next_ctrl], dtype=np.int16)), axis=0)
    device = model.patch.weight.device
    prior = torch.tensor(tok, device=device, dtype=torch.long).unsqueeze(0)
    attrs = torch.tensor(ctrl, device=device, dtype=torch.long).unsqueeze(0)
    cache = []
    hidden = model.encode(prior, attrs, collect=cache)
    return hidden[:, -1], cache


def combine(logits, batch, scale):
    if len(logits) == batch:
        return logits.float()
    pos, neg = logits.float().chunk(2)
    return neg + scale * (pos - neg)


def sample_pitch(scores, gen, settings, noise=None):
    ordered, indices = (scores / settings.temperature).sort(descending=True)
    probs = ordered.softmax(-1)
    ordered = ordered.masked_fill(probs.cumsum(-1) - probs > settings.top_p, -torch.inf)
    if noise is None:
        noise = torch.empty_like(ordered).exponential_(generator=gen)
    chosen = (ordered - noise.log()).argmax(-1, keepdim=True)
    return indices.gather(1, chosen).flatten()


def templates(model, h, song, slot, previous, reference, settings, rng):
    batch = settings.candidates
    singing = slot.count > 0
    section = song.sections[slot.section]
    harmony = combine(model.chord(h), 1, settings.guidance)[0]
    density = combine(model.density(h), 1, settings.guidance)[0, 1:7]
    ph = (harmony / 1.12).softmax(-1).tolist()
    pd = density.softmax(-1).tolist()
    optimum = max(range(len(ph)), key=ph.__getitem__)
    chords = rng.choices(range(len(ph)), weights=ph, k=batch)
    counts = [slot.count] * batch if singing else rng.choices(range(3, 7), weights=pd[2:], k=batch)
    chords[0] = optimum
    same = previous[-4] if slot.index >= 4 else None
    timings = []
    for i, count in enumerate(counts):
        if settings.counterpoint and i % 5 == 3:
            chords[i] = rng.choice((0, 1, 2, 3, 4, 5, 7, 8, 10, 11, 12))
        if reference and i % 4 != 0:
            chords[i] = reference.chord
        if same and slot.index % 4 < 3 and i % 5 == 1:
            chords[i] = same.chord
        if section.label == "outro" and slot.index == section.length - 1:
            chords[i] = 5 if song.minor else 0
            count = 1
        motif = reference or same
        if motif and i % 3 == 0:
            events = motif.vocal if singing else motif.instrumental
            if len(events) == count:
                timings.append(tuple((t, d) for t, _, d in events))
                continue
        timings.append(rhythm(rng, count, slot.stress, slot.final, song.genre))
    return timings, chords


def response_rhythms(song, slot, reference, settings, rng):
    if not settings.counterpoint or slot.count == 0:
        return None
    label = song.sections[slot.section].label
    if reference:
        if not reference.instrumental:
            return None
    elif not (slot.final or (slot.index % 4 == 0 and label in ("chorus", "bridge"))):
        return None
    patterns = answer_patterns(song.genre, slot.final)
    result = [rng.choice(patterns) for _ in range(settings.candidates)]
    if reference:
        timing = tuple((t, d) for t, p, d in reference.instrumental)
        for index in range(0, settings.candidates, 3):
            result[index] = timing
    return result


def simultaneous_cost(vocal, instrumental):
    value = 0.
    for t, p, d in instrumental:
        for s, q, length in vocal:
            overlap = max(0, min(t + d, s + length) - max(t, s))
            if not overlap:
                continue
            interval = abs(p - q)
            if interval == 0:
                value += .50 * overlap
            elif interval % 12 in (1, 6, 11):
                value += .46 * overlap
            elif interval % 12 in (3, 4, 8, 9):
                value -= .085 * overlap
            if t == s and d < 4:
                value += .19
    return value


def conditional_logits(decoder, x, a, width, scale):
    lx = x + decoder.current_a(a.repeat(len(x) // width)).to(x.dtype)
    return combine(decoder.v_head(lx), width, scale)


def section_boundary(model, traces, scale):
    # 计划中的末小节结束后，比较继续书写音乐和成对结束两个声部的联合概率。
    context = torch.cat([prepare(model, trace, tag(SOA))[0] for trace in traces])
    scores = boundary_scores(model, context, scale, [*LETTERS, ord("z")])
    if not scores["end_logp"] > scores["continue_logp"]:
        raise ValueError("模型仍要求续写当前段落，请检查分段长度")
    return scores


def boundary_scores(model, context, scale, legal_vocals):
    blank = torch.zeros(len(context), 2, WIDTH, device=context.device, dtype=torch.long)
    decoder = model.decoder
    state = decoder.states(context, blank)[:, 0]
    log_a = combine(decoder.a_head(state), 1, scale).log_softmax(-1)[0]
    def voice(a):
        token = torch.tensor([a], device=context.device)
        return conditional_logits(decoder, state, token, 1, scale).log_softmax(-1)[0]
    stop = log_a[EOA] + voice(EOA)[EOA]
    music = log_a[ord('"')] + voice(ord('"'))[legal_vocals].max()
    if not torch.stack([stop, music]).isfinite().all():
        raise FloatingPointError("段落判断的概率无效")
    return {"end_logp": float(stop), "continue_logp": float(music)}


def choose_bar(model, contexts, song, slot, previous, reference, settings, rng, gen):
    ctrl = features(song, slot)
    roots = [prepare(model, trace, ctrl) for trace in contexts]
    h = torch.cat([row[0] for row in roots])
    caches = [row[1] for row in roots]
    batch = settings.candidates
    device = h.device
    singing = slot.count > 0
    section = song.sections[slot.section]
    times, chords = templates(model, h, song, slot, previous, reference, settings, rng)
    responses = response_rhythms(song, slot, reference, settings, rng)
    tokens, actions, secondary, sizes = layouts(times, chords, singing, responses)
    limit = tokens.shape[-1]
    tokens = torch.tensor(tokens, device=device)
    sizes = torch.tensor(sizes, device=device)
    active = np.any(actions != 0, axis=0)
    backing_active = np.any(secondary != 0, axis=0)
    action = torch.tensor(actions, device=device)
    pitch_ids = torch.zeros((batch, 9), device=device, dtype=torch.long)
    logits_id = torch.tensor(LETTERS, device=device)
    notes = torch.tensor(MELODY, device=device)
    chord_fit = torch.tensor([[p % 12 in TONES[c] for p in MELODY] for c in chords], device=device)
    line = previous[-1].vocal if singing and previous else previous[-1].instrumental if previous else ()
    last = torch.full((batch,), line[-1][1] if line else -1, device=device)
    repeated = torch.zeros(batch, dtype=torch.long, device=device)
    total_logp = torch.zeros((batch, 2), dtype=torch.float32, device=device)
    active_count = torch.zeros_like(total_logp)
    guidance = settings.guidance
    branches = len(contexts)
    context = h.repeat_interleave(batch, dim=0)
    decoder = model.decoder
    cost = torch.zeros(batch, device=device)
    if responses is not None:
        accompaniment_ids = torch.zeros((batch, 5), device=device, dtype=torch.long)
        response_cmd = torch.tensor(secondary, device=device)
        previous_part = previous[-1].instrumental if previous else ()
        center = 73 if section.label in ("verse", "pre-chorus") else 64
        prev_ins = torch.full((batch,), previous_part[-1][1] if previous_part else center, device=device)
    starts = torch.tensor([[0] + [t for t, d in seq] + [0] * (8 - len(seq)) for seq in times],
                          device=device)
    refs = reference.vocal if singing and reference else ()
    expected = torch.tensor([0] + [p for _, p, _ in refs] + [0] * (8 - len(refs)), device=device)
    for base in range(0, limit, WIDTH):
        if base:
            prev = tokens[:, :, base - WIDTH:base]
            ctrl_i = torch.tensor(features(song, slot, base // WIDTH), device=device).view(1, 1, -1)
            output = []
            for branch, memory in enumerate(caches):
                updated = [] if base + WIDTH < limit else None
                next_h = model.encode(prev[:, None], ctrl_i.expand(batch, 1, -1), memory, updated)
                output.append(next_h[:, 0])
                caches[branch] = updated
            context = torch.cat(output)
        pair = tokens[:, :, base:base + WIDTH]
        for pos in range(WIDTH):
            idx = base + pos
            if not active[idx] and not backing_active[idx]:
                continue
            state = decoder.states(context, pair.repeat(branches, 1, 1))[:, pos]
            if backing_active[idx]:
                # 在同一位置先预测器乐，再将实际采样的器乐字符送入条件人声解码器。
                a_scores = combine(decoder.a_head(state), batch, guidance).index_select(1, logits_id)
                cmd_a = response_cmd[:, idx]
                num = cmd_a.abs()
                jump = (notes[None] - prev_ins[:, None]).abs()
                a_scores += 1.6 * chord_fit.float() - .32 * (jump - 5).clamp_min(0)
                a_scores -= .035 * (notes[None] - center).square() + .78 * (jump == 0)
                pick = sample_pitch(a_scores, gen, settings)
                tied = accompaniment_ids.gather(1, num[:, None]).flatten()
                new_note = torch.where(cmd_a > 0, pick, tied)
                accompaniment_ids.scatter_(1, num[:, None], new_note[:, None])
                value = pair[:, 1, pos]
                value.copy_(torch.where(cmd_a != 0, logits_id[new_note], value))
                p = notes[new_note]
                cost += (cmd_a > 0) * (.21 * ((p - prev_ins).abs() - 5).clamp_min(0))
                prev_ins = torch.where(cmd_a > 0, p, prev_ins)
            if not active[idx]:
                continue
            if singing:
                scores = conditional_logits(decoder, state, pair[:, 1, pos], batch, guidance)
            else:
                scores = combine(decoder.a_head(state), batch, guidance)
            scores = scores.index_select(1, logits_id)
            cmd = action[:, idx]
            number = cmd.abs()
            t = starts.gather(1, number[:, None])
            leap = (notes[None] - last[:, None]).abs()
            same_pitch = notes[None] == last[:, None]
            scores -= (leap - 5).clamp_min(0) * (last[:, None] >= 0) * .44
            scores -= same_pitch * (math.log(settings.repetition_penalty) + .85 * repeated[:, None])
            scores += settings.melodic_weight * ((t % 4 == 0) * chord_fit).float()
            if refs:
                aim = expected[number][:, None]
                scores -= (aim > 0) * (notes[None] - aim).abs() * .30
            pick = sample_pitch(scores, gen, settings)
            recalled = pitch_ids.gather(1, number[:, None]).flatten()
            result = torch.where(cmd > 0, pick, recalled)
            pitch_ids.scatter_(1, number[:, None], result[:, None])
            value = pair[:, 0 if singing else 1, pos]
            value.copy_(torch.where(cmd != 0, logits_id[result], value))
            p = notes[result]
            cost += ((last >= 0) & (cmd > 0)) * ((p - last).abs() - 5).clamp_min(0) * .46
            cost += ((cmd > 0) & (last == p)) * repeated * .66
            repeated = torch.where(cmd > 0, (last == p).long() * (repeated + 1), repeated)
            last = torch.where(cmd > 0, p, last)
        # 对完整候选小节逐字符计算联合概率，包括时值、和弦及空操作标记。
        v, a = decoder(context, pair.repeat(branches, 1, 1))
        for k, logits in enumerate((v, a)):
            lps = combine(logits, batch, guidance).log_softmax(-1)
            ll = lps.gather(2, pair[:, k, :, None])[:, :, 0]
            valid = F.pad(pair[:, k, :-1] != 0, (1, 0), value=True)
            valid = valid & (sizes.max(dim=1).values[:, None] > base)
            total_logp[:, k] += (ll * valid).sum(1)
            active_count[:, k] += valid.sum(1)
    pitches = notes[pitch_ids].tolist()
    if responses is not None:
        backing = notes[accompaniment_ids].tolist()
    actions_out = tokens.cpu().numpy()
    norm = (active_count / 10).pow(.86 if singing else 1.)
    neural = (total_logp / norm).sum(1).tolist()
    costs = cost.tolist()
    candidates = []
    target = 70 if section.label in ("chorus", "post-chorus") else 65
    target += (0, 1, 2, -1)[slot.index % 4] + (2 if not singing else 0)
    for k, stamps in enumerate(times):
        events = tuple((x, pitches[k][i + 1], d) for i, (x, d) in enumerate(stamps))
        chord = chords[k]
        bar = Bar(events, (), chord) if singing else Bar((), events, chord)
        penalties = costs[k]
        if responses is not None:
            response = tuple((x, backing[k][j + 1], d) for j, (x, d) in enumerate(responses[k]))
            bar = Bar(events, response, chord)
            penalties += simultaneous_cost(events, response)
            penalties += sum(.23 * d for t, p, d in response if p % 12 not in TONES[chord])
            penalties += .72 * sum(a[1] == b[1] for a, b in zip(response, response[1:]))
        if settings.counterpoint:
            if len(previous) >= 2 and all(ROOTS[z.chord] == ROOTS[chord] for z in previous[-2:]):
                penalties += 4.8
            if slot.index % 4 == 3 and len({ROOTS[z.chord] for z in previous[-3:] + [bar]}) < 3:
                penalties += 2.1
            if singing and slot.final and events[-1][0] + events[-1][2] > 14:
                penalties += .68
            if slot.index == 0 and section.label == "intro":
                penalties += 1.75 * (ROOTS[chord] != (9 if song.minor else 0))
        center = sum(p for t, p, d in events) / len(events)
        penalties += .29 * abs(center - target)
        if len(events) >= 3 and len({p for t, p, d in events}) == 1:
            penalties += 2.8
        for note_no, (start, pitch, dur) in enumerate(events):
            if pitch % 12 not in TONES[chord]:
                penalties += .61 * (start % 8 == 0) + .26 * max(0, dur - 3)
            if singing and (slot.stress >> note_no) & 1 and start % 4 and dur <= 2:
                penalties += .42
            if note_no and pitch == events[note_no - 1][1]:
                penalties += .42 if singing else .78
        if not singing and len(events) > 1 and len({p for t, p, d in events}) < 3:
            penalties += 1.25
        if slot.index >= 4 and slot.index % 4 == 2 and bar == previous[-4]:
            penalties += 1.4
        if reference and reference.chord != chord:
            penalties += 3.1
        if slot.final and events[-1][1] % 12 not in TONES[chord]:
            penalties += .85
        if previous and previous[-1].chord == chord and slot.index in (1, 2, 3):
            penalties += .58
        if section.label == "outro" and slot.index == section.length - 1:
            penalties += 3.2 * (events[-1][1] % 12 != ROOTS[chord])
        rank = neural[k] - penalties
        candidates.append((rank, k, bar))
    rank, k, bar = max(candidates, key=lambda x: x[0])
    if not math.isfinite(rank):
        raise FloatingPointError(rank)
    for j, pair in enumerate(pairs(bar)):
        block = actions_out[k, :, j * WIDTH:(j + 1) * WIDTH].astype(np.uint8)
        if (block[0].tobytes(), block[1].tobytes()) != pair:
            raise ValueError("解码字符与导出的乐谱不一致")
    return bar, {"section": slot.section, "bar": slot.index, "joint_logp": total_logp[k].sum().item(),
                 "rank": rank, "unique": len({b for _, _, b in candidates}),
                 "vocal": bar.streams()[0], "accompaniment": bar.streams()[1]}


@torch.inference_mode()
def compose(model, song, settings):
    if settings.joint_characters:
        from .joint import choose_pair
        choose = choose_pair
        if settings.fast:
            from .accelerate import CharacterGraph
            choose = partial(choose_pair, sampler=CharacterGraph(model, settings))
    else:
        choose = choose_bar
    rng = random.Random(settings.seed)
    gen = torch.Generator(device=model.patch.weight.device).manual_seed(settings.seed)
    slots, alignment = schedule(song)
    traces = [Trace.new(song)]
    if settings.guidance != 1:
        traces.append(Trace.new(song, False))
    bars, receipt, seen, motif = [], [], {}, {}
    for sec_no, section in enumerate(song.sections):
        for i, trace in enumerate(traces):
            trace.start(section, i == 0)
        begin = len(bars)
        for index in range(section.length):
            slot = slots[len(bars)]
            if settings.reprise and section in seen and section.lines:
                src = seen[section] + index
                bar = bars[src]
                detail = {"section": sec_no, "bar": index, "reprise_from": src + 1}
            else:
                ref = motif.get((section.label, index))
                bar, detail = choose(model, traces, song, slot, bars, ref, settings, rng, gen)
            if len(bar.vocal) != slot.count:
                raise ValueError((bar, slot))
            bars.append(bar)
            receipt.append(detail)
            for trace in traces:
                trace.add(song, slot, bar)
            motif.setdefault((section.label, index), bar)
        if settings.predict_boundary:
            receipt[-1]["boundary"] = section_boundary(model, traces, settings.guidance)
        for trace in traces:
            trace.end()
        seen.setdefault(section, begin)
        print(f"{section.label} {begin + 1}-{len(bars)}", flush=True)
    traces[0].mark(EOD)
    return bars, traces[0], alignment, receipt


def run(model, checkpoint, song, destination, settings):
    dest = Path(destination)
    dest.mkdir(parents=True)
    t0 = time.perf_counter()
    if settings.open_form:
        from .form import generate_sections
        song, bars, trace, alignment, receipt = generate_sections(model, song, settings)
    else:
        bars, trace, alignment, receipt = compose(model, song, settings)
    elapsed = time.perf_counter() - t0
    export_score(dest, song, bars)
    save_json(dest / "alignment.json", alignment)
    save_json(dest / "chain.json", trace.report())
    save_json(dest / "generation.json", {"checkpoint": Path(checkpoint).as_posix(), "settings": asdict(settings),
              "seconds": elapsed, "patches": sum(trace.targets), "measures": len(bars), "bars": receipt})
    print(f"{song.title} {len(bars)} bars {elapsed:.2f} s", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--song", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--candidates", type=int, default=96)
    p.add_argument("--guidance", type=float, default=1.5)
    p.add_argument("--temperature", type=float, default=1.)
    p.add_argument("--seed", type=int, default=7341)
    p.add_argument("--counterpoint", action="store_true")
    p.add_argument("--joint-characters", action="store_true")
    p.add_argument("--predict-boundary", action="store_true")
    p.add_argument("--open-form", action="store_true")
    p.add_argument("--fast", action="store_true")
    args = p.parse_args()
    model = load_weights(args.checkpoint, dtype=torch.bfloat16).eval()
    settings = Sampling(args.candidates, args.seed, args.guidance, args.temperature,
                        counterpoint=args.counterpoint, predict_boundary=args.predict_boundary,
                        joint_characters=args.joint_characters or args.open_form or args.fast,
                        open_form=args.open_form, fast=args.fast)
    for file in args.song:
        run(model, args.checkpoint, Song.load(file), args.out / file.stem, settings)


if __name__ == "__main__":
    main()
