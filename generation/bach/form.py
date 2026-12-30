from dataclasses import asdict, replace
import math
import random

import torch

from .compose import LETTERS, boundary_scores, prepare
from .joint import choose_pair
from .patches import EOD, Trace, open_control, pairs, serialize
from .prosody import Slot, schedule


def endings(sung):
    # 器乐段按四小节乐句收束，歌词唱完后允许两小节或四小节的器乐过渡。
    if sung:
        return {sung: 0., sung + 2: -1.75, sung + 4: -3.5}
    return {4: 0., 8: 0., 12: -.9}


def advance(prefix, scores, penalty):
    # 在合法的“结束”和“续写”之间归一化，再计算沿途各次选择的联合对数概率。
    stop, play = scores["end_logp"], scores["continue_logp"]
    norm = max(stop, play) + math.log1p(math.exp(-abs(stop - play)))
    return prefix + stop - norm + penalty, prefix + play - norm


@torch.inference_mode()
def generate_sections(model, song, settings):
    # 每次在同一隐藏状态下对成对的 EOA 与合法的音乐开头打分。
    # 有歌词待唱时必须继续。唱完后，模型可以续写器乐声部。
    rng = random.Random(settings.seed)
    gen = torch.Generator(device=model.patch.weight.device).manual_seed(settings.seed)
    sampler = None
    if settings.fast:
        from .accelerate import CharacterGraph
        sampler = CharacterGraph(model, settings)
    encode = sampler.context if sampler else prepare
    slots, _ = schedule(song)
    traces = [Trace.new(song, open_form=True)]
    if settings.guidance != 1:
        traces.append(Trace.new(song, False, open_form=True))
    bars, records, sections = [], [], []
    seen, motif = {}, {}
    for no, section in enumerate(song.sections):
        sung = [slot for slot in slots if slot.section == no and section.lines
                and slot.index < section.length - section.tail]
        if section.lines and len(sung) != section.length - section.tail:
            raise ValueError(section)
        for i, trace in enumerate(traces):
            trace.start(section, i == 0)
        first = len(bars)
        index = 0
        choices = endings(len(sung))
        candidates = []
        prefix = 0.
        while True:
            slot = sung[index] if index < len(sung) else Slot(no, index, 0, 0, -1, index % 2 == 1)
            ctrl = traces[0].control(song, slot)
            if index and not slot.count and ctrl != open_control(traces[0].ctrl[-1], advance=True):
                raise ValueError((ctrl, slot))
            roots = [encode(model, trace, ctrl) for trace in traces]
            state = torch.cat([h for h, _ in roots])
            eligible = index in choices
            legal = [*LETTERS, ord("z")] if slot.count else [ord("z")]
            scores = boundary_scores(model, state, settings.guidance, legal)
            if eligible:
                rank, prefix = advance(prefix, scores, choices[index])
                candidates.append({"bars": index, **scores, "rank": rank,
                                   "penalty": choices[index], "prefix": prefix})
                # 后面的每个条件概率都不超过一，可以精确地剪掉不可能获胜的分支。
                best = max(candidates, key=lambda c: c["rank"])
                remaining = [p for i, p in choices.items() if i > index]
                if not remaining or best["rank"] >= prefix + max(remaining):
                    break
            if slot.count and settings.reprise and section in seen:
                source = seen[section] + index
                bar = bars[source]
                detail = {"section": no, "bar": index, "reprise_from": source + 1}
            else:
                ref = motif.get((section.label, index, bool(slot.count)))
                bar, detail = choose_pair(model, traces, song, slot, bars, ref, settings, rng, gen,
                                          roots=roots, sampler=sampler)
            detail["before"] = {**scores, "can_end": eligible}
            if len(bar.vocal) != slot.count:
                raise ValueError((bar, slot))
            bars.append(bar)
            records.append(detail)
            for trace in traces:
                trace.add(song, slot, bar)
            index += 1
        index = best["bars"]
        length = first + index
        explored = [asdict(b) for b in bars[length:]]
        if len(bars) > length:
            cut = sum(len(pairs(b)) for b in bars[length:])
            for trace in traces:
                del trace.tokens[-cut:]
                del trace.ctrl[-cut:]
                del trace.targets[-cut:]
            del bars[length:]
            del records[length:]
        records[-1]["boundary"] = {"end_logp": best["end_logp"], "continue_logp": best["continue_logp"],
                                    "choices": candidates, "lookahead": explored}
        for j, bar in enumerate(bars[first:]):
            motif.setdefault((section.label, j, bool(bar.vocal)), bar)
        for trace in traces:
            trace.end()
        seen.setdefault(section, first)
        part = replace(section, tail=index - len(sung)) if section.lines else replace(section, bars=index)
        sections.append(part)
        print(part.label, first + 1, len(bars), "EOA", round(best["end_logp"], 4), flush=True)
    traces[0].mark(EOD)
    result = replace(song, sections=tuple(sections))
    final_slots, alignment = schedule(result)
    if serialize(result, final_slots, bars, open_form=True) != traces[0]:
        raise ValueError("导出乐谱的控制条件与逐小节生成记录不一致")
    return result, bars, traces[0], alignment, records
