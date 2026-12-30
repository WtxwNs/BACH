from functools import cache
import math

import numpy as np
import torch

from .compose import (MELODY, combine, conditional_logits, prepare, sample_pitch,
                      simultaneous_cost)
from .patches import NOOP, WIDTH, pairs
from .score import Bar, CHORDS, ROOTS, TONES, UNITS, letter


DONE = 0
UNUSED = -1
HARMONY = 16 * 128


class Allowed:
    def __init__(self):
        self.states = [{0: (DONE, UNUSED)}]
        self.empty = self.add({NOOP: (DONE, UNUSED)})
        self.voice = [self.events(0, n, n, True) for n in range(9)]
        self.ins = [self.harmony("", n) for n in (0, 1, 2)]
        targets = np.full((len(self.states), 128), -1, np.int64)
        actions = np.full_like(targets, UNUSED)
        for src, edges in enumerate(self.states):
            if not edges:
                raise ValueError(src)
            for token, (dest, event) in edges.items():
                targets[src, token] = dest
                actions[src, token] = event
        self.targets = torch.from_numpy(targets)
        self.actions = torch.from_numpy(actions)

    def add(self, edges):
        if not edges:
            return None
        self.states.append(edges)
        return len(self.states) - 1

    @cache
    def events(self, tick, low, high, allow_rest):
        # 每个小节包含十六个单位。low 和 high 限制剩余音符数量。
        if tick > 16 - low or high < low:
            return None
        if tick == 16:
            return self.add({ord("|"): (DONE, UNUSED)})
        edges = {}
        if high > 0:
            target = self.length(tick, max(0, low - 1), high - 1, True)
            if target is not None:
                for pitch in MELODY:
                    edges[ord(letter(pitch, "C"))] = (target, tick * 128 + pitch)
        if allow_rest and tick + low < 16:
            target = self.length(tick, low, high, False)
            if target is not None:
                edges[ord("z")] = (target, tick * 128)
        return self.add(edges)

    @cache
    def length(self, tick, low, high, allow_rest):
        # 一个单位的音符不写数字，直接选择后续符号。12 与 16 共用首位数字。
        edges, tens = {}, {}
        for count in UNITS:
            target = self.events(tick + count, low, high, allow_rest)
            if target is None:
                continue
            if count == 1:
                edges.update(self.states[target])
            elif count < 10:
                edges[ord(str(count))] = (target, UNUSED)
            else:
                tens[ord(str(count)[1])] = (target, UNUSED)
        if tens:
            edges[ord("1")] = (self.add(tens), UNUSED)
        return self.add(edges)

    def harmony(self, prefix, minimum):
        edges = {}
        names = [f'"{chord}"' for chord in CHORDS]
        for name in names:
            if name.startswith(prefix):
                char = name[len(prefix)]
                extended = prefix + char
                if ord(char) in edges:
                    continue
                if extended == name:
                    edges[ord(char)] = (self.events(0, minimum, 8, True), HARMONY + names.index(name))
                else:
                    edges[ord(char)] = (self.harmony(extended, minimum), UNUSED)
        return self.add(edges)


@cache
def tables(device):
    allowed = Allowed()
    return (allowed.targets.to(device), allowed.actions.to(device), allowed.voice, allowed.ins, allowed.empty)


def emitted(items):
    times = [divmod(value, 128) for value in items if 0 <= value < HARMONY]
    if not times or times[0][0] != 0:
        raise ValueError(times)
    return tuple((t, pitch, following - t) for (t, pitch), (following, _) in
                 zip(times, times[1:] + [(16, 0)], strict=True) if pitch)


def as_bar(items):
    vocal, instrumental = items
    chord, = [i - HARMONY for i in instrumental if i >= HARMONY]
    return Bar(emitted(vocal), emitted(instrumental), chord)


def phrase_cost(slot, bar, previous, section):
    cost = 0.
    if not bar.vocal:
        notes = bar.instrumental
        if slot.index:
            prior = previous[-1].instrumental
            if notes == prior:
                cost += 2.1
        if len(notes) > 4:
            cost += .62 * sum(a[1] == b[1] for a, b in zip(notes, notes[1:]))
            cost += .65 * max(0, 4 - len({p for _, p, _ in notes}))
        return cost
    last = previous[-1].vocal[-1] if slot.continuing else None
    for i, (on, pitch, length) in enumerate(bar.vocal):
        if last is not None:
            start, before, duration = last
            gap = on - start - duration + (16 if i == 0 else 0)
            connected = bool(slot.joins & (1 << i))
            cost += (1.5 if connected else .62) * max(0, gap - int(not connected))
            cost += .76 * max(0, gap - 3)
            if connected:
                cost += .72 * max(0, abs(before - pitch) - 4)
                cost += .28 * max(0, duration - 5)
        if i == len(bar.vocal) - 1 and slot.final:
            cost += .58 * max(0, 4 - length)
            cost += .28 * max(0, 12 - on - length)
        last = (on, pitch, length)
    if slot.continuing:
        line = previous[-1].vocal + bar.vocal
        pitches = [p for _, p, _ in line]
        cost += .72 * max(0, 4 - (max(pitches) - min(pitches)))
        cost += .6 * max(0, len(pitches) - 2 * len(set(pitches)))
        if section.label == "chorus" and slot.index >= 3:
            model = previous[-3].vocal + previous[-2].vocal
            if len(model) == len(line):
                cost += .08 * sum(abs(a[1] - b[1]) for a, b in zip(line, model))
        if slot.index >= 5:
            early = previous[-5].vocal + previous[-4].vocal
            if early == line:
                cost += 2.3
    return cost


def preference(song, slot, bar, previous, reference):
    # 音符、和弦和时值都已由模型给出。只在完整的小节之间比较音乐连贯性。
    section = song.sections[slot.section]
    singing = slot.count > 0
    line = bar.vocal if singing else bar.instrumental
    prior = ()
    if previous:
        prior = previous[-1].vocal if singing else previous[-1].instrumental
    if reference:
        motif = reference.vocal if singing else reference.instrumental
    else:
        motif = ()
    strong = section.label in ("chorus", "bridge", "post-chorus")
    center = (70 if strong else 65) + (0, 1, 2, -1)[slot.index % 4]
    cost = .22 * abs(sum(n[1] for n in line) / len(line) - center)
    if song.word_phrasing:
        cost += phrase_cost(slot, bar, previous, section)
    if singing:
        cost += .88 * max(0, line[0][0] - (2 if slot.final else 1))
        cost += .40 * max(0, 10 - sum(length for _, _, length in line))
    elif section.label != "outro" or slot.index + 1 != section.length:
        cost += 1.5 * max(0, 3 - len(line)) + .43 * line[0][0]
    if slot.index >= 4 and bar == previous[-4]:
        cost += 2.1 if slot.index % 4 in (1, 2, 3) else .7
    if slot.index >= 2 and line == (previous[-2].vocal if singing else previous[-2].instrumental):
        cost += 1.6
    tones = TONES[bar.chord]
    last = prior[-1][1] if prior else None
    for j, (t, p, length) in enumerate(line):
        if last is not None:
            cost += .47 * max(0, abs(p - last) - 5)
            cost += .42 * (last == p)
        if p % 12 not in tones:
            cost += .65 * (t % 8 == 0) + .28 * max(0, length - 3)
        if singing:
            cost += .65 * (length == 1)
            if slot.stress >> j & 1:
                cost += .35 * (t % 4 != 0)
        last = p
    if len(line) >= 3 and len({p for _, p, _ in line}) == 1:
        cost += 3.
    if slot.final:
        cost += .8 * (last % 12 not in tones)
        cost += .65 * (singing and line[-1][0] + line[-1][2] > 14)
    root = ROOTS[bar.chord]
    if previous and ROOTS[previous[-1].chord] == root:
        cost += .95
        if len(previous) > 1 and ROOTS[previous[-2].chord] == root:
            cost += 4.
    if slot.index % 4 == 3 and len({ROOTS[b.chord] for b in previous[-3:] + [bar]}) < 3:
        cost += 3.2
    if len(previous) >= 6 and len({ROOTS[b.chord] for b in previous[-6:] + [bar]}) < 3:
        cost += 5.5
    if reference:
        cost += 2.6 * (reference.chord != bar.chord)
        if len(motif) == len(line):
            cost += .12 * sum(abs(a[1] - b[1]) + .7 * abs(a[0] - b[0]) for a, b in zip(motif, line))
    if singing and bar.instrumental:
        cost += simultaneous_cost(bar.vocal, bar.instrumental)
        cost += .25 * sum(d for _, p, d in bar.instrumental if p % 12 not in tones)
        cost -= 3.4 if slot.final or strong else .35
    if section.label == "outro" and slot.index + 1 == section.length:
        cost += 4 * (root != (9 if song.minor else 0)) + .9 * (len(line) - 1) + 2 * (last % 12 != root)
    return cost


def decode_fragment(decoder, settings, h, initial, needed, chord, gen=None, noise=None):
    batch = settings.candidates
    branches = len(h) // batch
    device = h.device
    nxt, emission, _, _, _ = tables(device)
    node = list(initial.unbind(0))
    in_chord = chord.clone()
    pair = torch.zeros((batch, 2, WIDTH), dtype=torch.long, device=device)
    commands = torch.full_like(pair, UNUSED)
    likelihood = torch.zeros(batch, 2, dtype=torch.float32, device=device)
    counts = torch.zeros_like(likelihood)
    order = torch.arange(batch, device=device)
    spread = torch.where(order % 4 == 0, .44, torch.where(order % 4 == 1, .68, 1.))
    rhythm = torch.where(order % 3 == 0, .75, 1.)
    if settings.fast:
        projected = decoder.prepare_stream(h)
        past = None
        previous = torch.full((len(h), 2), 256, dtype=torch.long, device=device)
    for pos in range(WIDTH):
        if settings.fast:
            state, past = decoder.step(projected, previous, pos, past)
        else:
            state = decoder.states(h, pair.repeat(branches, 1, 1))[:, pos]
        for stream in (1, 0):
            if stream:
                logits = combine(decoder.a_head(state), batch, settings.guidance)
            else:
                logits = conditional_logits(decoder, state, pair[:, 1, pos], batch, settings.guidance)
            allowed = nxt[node[stream]] >= 0
            # 对和弦和节奏采用不同的采样温度。联合似然由原始预测分布计算。
            factor = torch.where(in_chord, spread, rhythm) if stream else rhythm
            choice = sample_pitch((logits * factor[:, None]).masked_fill(~allowed, -torch.inf), gen, settings,
                                  None if noise is None else noise[pos, 1 - stream])
            active = needed if pos == 0 else needed & (pair[:, stream, pos - 1] != 0)
            lp = logits.log_softmax(-1).gather(1, choice[:, None]).flatten()
            likelihood[:, stream] += lp * active
            counts[:, stream] += active
            pair[:, stream, pos] = choice
            action = emission[node[stream], choice]
            commands[:, stream, pos] = action
            if stream:
                in_chord &= action < HARMONY
            node[stream] = nxt[node[stream], choice]
        if settings.fast:
            previous = pair[:, :, pos].repeat(branches, 1)
    return pair, commands, likelihood, counts, torch.stack(node), in_chord


def choose_pair(model, contexts, song, slot, previous, reference, settings, rng, gen, roots=None, sampler=None):
    if roots is None:
        encode = sampler.context if sampler else prepare
        roots = [encode(model, trace, trace.control(song, slot)) for trace in contexts]
    batch = settings.candidates
    h = torch.cat([x[0] for x in roots]).repeat_interleave(batch, dim=0)
    device = h.device
    _, _, voice, ins, empty = tables(device)
    first = ins[0] if slot.count else ins[1]
    other = ins[1] if slot.count else ins[2]
    section = song.sections[slot.section]
    if settings.counterpoint and slot.count:
        if slot.final or (slot.index % 4 == 0 and section.label in ("chorus", "bridge")):
            first = ins[1]
    if not slot.count and not (section.label == "outro" and slot.index + 1 == section.length):
        first = ins[2]
    start = [first] * (batch // 2) + [other] * (batch - batch // 2)
    node = [torch.full((batch,), voice[slot.count], device=device, dtype=torch.long),
            torch.tensor(start, device=device)]
    tokens = torch.zeros((batch, 2, 2 * WIDTH), dtype=torch.long, device=device)
    commands = torch.full_like(tokens, UNUSED)
    likelihood = torch.zeros(batch, 2, dtype=torch.float32, device=device)
    counts = torch.zeros_like(likelihood)
    needed = torch.ones(batch, dtype=torch.bool, device=device)
    in_chord = needed.clone()
    # 每个合法音符的字符数量都不超过它占用的十六分音符数量。
    # 加上一个和弦与小节线，至多需要两组长度为 16 的字符片段。
    for fragment in range(2):
        offset = fragment * WIDTH
        if fragment:
            needed = (node[0] != DONE) | (node[1] != DONE)
            rows = needed.nonzero().flatten()
            if rows.numel() == 0:
                break
            ctrl = torch.tensor(contexts[0].control(song, slot, fragment), device=device).view(1, 1, -1)
            # 完成小节的候选无需再次通过小节级 Transformer。
            if settings.fast:
                selected = tokens.index_select(0, rows)[:, None, :, :WIDTH]
                for j, (_, memory) in enumerate(roots):
                    values = model.encode(selected, ctrl.expand(len(rows), 1, -1), past=memory)[:, 0]
                    h[j * batch:(j + 1) * batch].index_copy_(0, rows, values)
            else:
                h = torch.cat([model.encode(tokens[:, None, :, :WIDTH], ctrl.expand(batch, 1, -1),
                                            past=memory)[:, 0] for _, memory in roots])
            node = [torch.where((x == DONE) & needed, empty, x) for x in node]
        if sampler is None:
            decoded = decode_fragment(model.decoder, settings, h, torch.stack(node), needed, in_chord, gen=gen)
        else:
            decoded = sampler.sample(h, torch.stack(node), needed, in_chord, gen)
        pair, actions, ll, length, states, in_chord = decoded
        tokens[:, :, offset:offset + WIDTH] = pair
        commands[:, :, offset:offset + WIDTH] = actions
        likelihood += ll
        counts += length
        node = list(states.unbind(0))
    if torch.stack(node).ne(DONE).any():
        raise ValueError("小节未能完整生成")
    logp = likelihood.sum(1).tolist()
    scores = (likelihood / (counts / 10.).pow(.9)).sum(1).tolist()
    bars = [as_bar(item) for item in commands.tolist()]
    data = tokens.to(torch.uint8).cpu().numpy()
    for idx, bar in enumerate(bars):
        if len(bar.vocal) != slot.count:
            raise ValueError((bar, slot))
        for j, original in enumerate(pairs(bar)):
            actual = data[idx, :, j * WIDTH:(j + 1) * WIDTH]
            if original != tuple(x.tobytes() for x in actual):
                raise ValueError((original, actual, bar))
    rank, k = max((scores[j] - preference(song, slot, bar, previous, reference), j)
                  for j, bar in enumerate(bars))
    if not math.isfinite(rank):
        raise FloatingPointError(rank)
    selected = bars[k]
    return selected, {"section": slot.section, "bar": slot.index, "joint_logp": logp[k],
                      "rank": rank, "unique": len(set(bars)), "distinct_chords": len({b.chord for b in bars}),
                      "vocal": selected.streams()[0], "accompaniment": selected.streams()[1]}
