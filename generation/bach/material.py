import math
import random
from functools import lru_cache
from itertools import combinations

from .score import Bar, GENRES, MAJOR, ROOTS, Section, Song, TONES
from .prosody import Slot


PROGRESSIONS = (
    ((0, 4, 5, 3), (0, 5, 3, 4), (3, 0, 4, 5), (0, 2, 3, 4), (0, 3, 5, 4),
     (3, 4, 2, 5), (0, 4, 3, 0), (3, 0, 1, 4), (0, 3, 0, 4), (0, 5, 1, 4),
     (1, 4, 0, 5), (3, 4, 0, 0), (0, 2, 5, 3), (0, 5, 2, 3), (3, 5, 0, 4),
     (0, 4, 5, 2, 3, 0, 1, 4), (0, 3, 1, 4, 2, 5, 1, 4)),
    ((5, 3, 0, 4), (5, 4, 3, 4), (5, 2, 3, 0), (5, 3, 4, 2), (5, 1, 4, 0),
     (5, 4, 0, 3), (5, 2, 3, 2), (3, 4, 5, 5), (5, 3, 1, 2), (1, 5, 3, 2),
     (3, 0, 4, 5), (5, 4, 3, 2), (5, 2, 1, 4), (5, 3, 0, 2, 5, 3, 1, 2)),
)
RANGES = {
    "pop": (86, 128), "rock": (96, 152), "soul": (72, 112), "electronic": (98, 138),
    "country": (84, 130), "ballad": (64, 95), "folk": (76, 118), "funk": (92, 124),
}


def harmony(rng, style, minor, section, n):
    prog = rng.choice(PROGRESSIONS[int(minor)])
    progression = [prog[i % len(prog)] for i in range(n)]
    if section == "pre-chorus":
        progression[-1] = 2 if minor else 4
    if section == "outro":
        progression[-1] = 5 if minor else 0
    if section in ("chorus", "bridge") and n >= 8 and rng.random() < .49:
        alt = rng.choice(PROGRESSIONS[int(minor)])
        progression[-4:] = alt[-4:]
    prob = {"soul": .76, "funk": .51, "ballad": .31, "folk": .09, "rock": .03}.get(style, .17)
    colorful = []
    for degree in progression:
        if rng.random() < prob:
            degree += 7
        elif degree in (0, 3, 4) and rng.random() < .10:
            degree = rng.choice({0: (14, 18), 3: (15, 19), 4: (16, 17)}[degree])
        colorful.append(degree)
    return colorful


@lru_cache(maxsize=128)
def rhythm_pool(count, final, syncopated):
    if count < 1 or count > 8:
        raise ValueError(count)
    # 对四分音符、八分音符及切分节奏分别分配权重。
    pools = []
    for accent in range(4):
        seqs, cdf = [], []
        total = 0
        seeds = list(combinations(range(0, 16, 2), count))
        if syncopated or count > 4:
            seeds += list(combinations((0, 2, 3, 4, 6, 7, 8, 10, 11, 12, 14), count))
        for seq in seeds:
            if seq[0] > (2 if final else 6):
                continue
            lens = [y - x for x, y in zip(seq, seq[1:] + (16,))]
            if any(a == b == 1 for a, b in zip(lens, lens[1:])):
                continue
            score = -0.23 * seq[0] - .75 * (final and lens[-1] < 4)
            for k, (t, gap) in enumerate(zip(seq, lens)):
                score += .49 * (t % 4 == 0) + .15 * (t in (0, 8))
                score -= (.32 if syncopated else 1.15) * (t % 2) + .12 * (gap == 1)
                score += .45 * (k % 4 == accent and t % 4 == 0)
                if k < count - 1:
                    score -= .25 * abs(gap - min(6, 15 / count)) + .32 * (gap not in (2, 3, 4, 6, 8))
                else:
                    score += .42 * (final and gap >= 4)
            total += math.exp(score)
            seqs.append(seq)
            cdf.append(total)
        pools.append((seqs, cdf))
    return pools


def rhythm(rng, count, stress, final, genre):
    sync = genre in ("pop", "soul", "funk", "electronic")
    accent = (stress & -stress).bit_length() - 1 if stress else 0
    choices, weights = rhythm_pool(count, final, sync)[accent % 4]
    starts = rng.choices(choices, cum_weights=weights, k=1)[0]
    points = []
    for i, (x, y) in enumerate(zip(starts, starts[1:] + (16,))):
        gap = y - x
        if i == count - 1 and final and gap >= 3:
            gap -= rng.choice((0, 1, 2, 2, 2, min(4, gap - 2)))
        elif gap > 2 and rng.random() < (.40 if genre == "funk" else .16):
            gap -= rng.choice((1, 1, 2))
        points.append((x, gap))
    return tuple(points)


@lru_cache(maxsize=32768)
def pitch_pool(chord, previous, center, strong, cadence, direction):
    pitches, cdf, total = [], [], 0.0
    for pitch in range(55, 80):
        if pitch % 12 not in MAJOR or abs(pitch - center) > 8:
            continue
        delta = pitch - previous
        if abs(delta) > 10:
            continue
        score = -.038 * (pitch - center) ** 2 - .021 * (delta - direction) ** 2
        score -= .90 * (abs(delta) > 5) + .45 * (abs(delta) == 6)
        score += .68 * (abs(delta) in (1, 2)) + .34 * (delta == 0)
        score += (2.0 if strong else .32) * (pitch % 12 in TONES[chord])
        score += cadence * (1.6 * (pitch % 12 == ROOTS[chord]) + .85 * (pitch % 12 in TONES[chord]))
        total += math.exp(score)
        pitches.append(pitch)
        cdf.append(total)
    return pitches, cdf


def tune(rng, chord, times, last, center, contour, stress, finish):
    notes = []
    for j, (t, length) in enumerate(times):
        strong = t % 8 == 0 or length >= 5 or (stress >> j) & 1 == 1
        cadence = int(j == len(times) - 1 and finish)
        target = max(59, min(75, center + contour[j % len(contour)]))
        previous = last if last is not None else target
        if abs(previous - target) > 10:
            previous += 5 if previous < target else -5
        direction = 2 if target > previous else -2 if previous > target else 0
        pitches, weights = pitch_pool(chord, previous, target, strong, cadence, direction)
        last = rng.choices(pitches, cum_weights=weights, k=1)[0]
        notes.append((t, last, length))
    return tuple(notes)


CONTOURS = (
    (-2, 0, 2, 3, 2, 0), (0, 2, 4, 5, 3, 1), (2, 2, -1, -3, 0, 1),
    (0, -2, 1, 2, 0), (3, 2, 1, -1, -3), (1, 0, 0, 1, 3, 4),
    (-3, -2, 0, 0, 1, 3), (1, 2, 1, -2, -1, 1), (0, 0, 0, 0, 2, 0),
)


def synthetic_song(index, base_seed=44077):
    rng = random.Random(base_seed + index)
    genre = rng.choice(GENRES)
    minor = rng.random() < .43
    tempo = rng.randint(*RANGES[genre])
    center = rng.randint(61, 68)
    labels = ["intro", "verse"]
    if rng.random() < .5:
        labels.append("pre-chorus")
    labels.append("chorus")
    if rng.random() < .82:
        if rng.random() < .3:
            labels.append("interlude")
        labels.extend(["verse", "chorus"])
    if rng.random() < .76:
        labels.extend(["bridge", "chorus"])
    labels.append("outro")
    nverse = rng.choice((8, 8, 12, 16))
    nchorus = rng.choice((8, 8, 12, 16))
    sections, slots, bars, cache = [], [], [], {}
    last = None
    for si, label in enumerate(labels):
        size = {"verse": nverse, "chorus": nchorus, "bridge": rng.choice((4, 8)),
                "pre-chorus": 4}.get(label, rng.choice((4, 4, 8)))
        sections.append(Section(label, (), size))
        if label in cache:
            old_slots, old_bars = cache[label]
            slots.extend(Slot(si, s.index, s.count, s.stress, s.line, s.final) for s in old_slots)
            bars.extend(old_bars)
            last = bars[-1].vocal[-1][1] if bars[-1].vocal else None
            continue
        progression = harmony(rng, genre, minor, label, size)
        singing = label in ("verse", "pre-chorus", "chorus", "bridge")
        focus = center + {"chorus": 5, "pre-chorus": 3, "bridge": 2, "verse": -1}.get(label, 4)
        density = rng.randint(3, 5) + (label == "verse") - (tempo >= 130)
        motifs = [rng.choice(CONTOURS) for _ in range(4)]
        for i, chord in enumerate(progression):
            final = bool(i % 2)
            n = max(1, min(8, density + rng.choice((-1, 0, 0, 0, 1, 2)) - int(final)))
            if not singing:
                n = rng.randint(1, 6)
            stress = rng.randrange(1, 1 << n)
            times = rhythm(rng, n, stress, final, genre)
            if i >= 4 and i % 4 < 3 and rng.random() < .69:
                earlier = bars[-4].vocal if singing else bars[-4].instrumental
                n = len(earlier)
                stress = slots[-4].stress
                times = tuple((on, d) for on, _, d in earlier)
            motion = (0, 1, 2, -1)[i % 4]
            notes = tune(rng, chord, times, last, focus + motion, motifs[i % 4], stress, final)
            if i >= 4 and bars[-4].chord == chord and rng.random() < .45:
                previous = bars[-4].vocal if singing else bars[-4].instrumental
                if len(previous) == n:
                    notes = previous
            last = notes[-1][1]
            if singing:
                bar = Bar(notes, (), chord)
                slot = Slot(si, i, n, stress, i // 2, final)
            else:
                bar = Bar((), notes, chord)
                slot = Slot(si, i, 0, 0, -1, final)
            bars.append(bar)
            slots.append(slot)
        cache[label] = slots[-size:], bars[-size:]
    song = Song(f"Study {index}", f"{genre}, {tempo} bpm, {'minor' if minor else 'major'}",
                genre, tempo, "C", minor, tuple(sections))
    return song, slots, bars
