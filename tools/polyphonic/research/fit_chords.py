"""Fits the chord reader (PolyChords.cpp): how strongly a chord's root, third, fifth, seventh and extensions sound in real playing, and how strongly what
is not in the chord does, each as struck in the chord's own time and as ringing on from before it. Learned on GuitarSet's tuning takes only
(evaluate_guitarset.py says which), with random chords from known notes beside them so that it does not become a guitar's reader.

  python fit_chords.py --data GUITARSET --work WORK [--search]"""
import argparse, collections, itertools, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import evaluate_guitarset as gs

QUALITIES = [[0, 4, 7], [0, 3, 7], [0, 4, 7, 10], [0, 4, 7, 11], [0, 3, 7, 10], [0, 3, 6], [0, 3, 6, 10], [0, 3, 6, 9], [0, 4, 8], [0, 5, 7], [0, 2, 7], [0, 5, 7, 10],
             [0, 4, 7, 9], [0, 3, 7, 9], [0, 7], [0, 2, 4, 7], [0, 2, 3, 7], [0, 2, 4, 7, 10], [0, 2, 4, 7, 11], [0, 2, 3, 7, 10], [0, 3, 7, 11], [0, 2, 4, 7, 9],
             [0, 4, 8, 10], [0, 2, 3, 7, 9], [0, 4, 6, 10], [0, 4, 8, 11], [0, 1, 4, 7, 10], [0, 3, 4, 7, 10], [0, 4, 6, 7, 10], [0, 4, 7, 8, 10], [0, 2, 5, 7, 10],
             [0, 2, 4, 5, 7, 10], [0, 3, 5, 7, 10], [0, 2, 3, 5, 7, 10], [0, 4, 7, 9, 10], [0, 2, 4, 7, 9, 10], [0, 2, 3, 7, 9, 10], [0, 2, 3, 5, 7, 9, 10],
             [0, 4, 7, 9, 11], [0, 2, 4, 7, 9, 11], [0, 4, 6, 7, 11], [0, 2, 4, 6, 7, 11], [0, 4, 5, 7], [0, 3, 5, 7]]
ROOT, THIRD, FIFTH, SEVENTH, EXT, OUT = range(6)
STRUCK = np.array([0, .03, .08, .16, .3, .5, .75])      # bins of a pitch class's struck level against the strongest (0 alone is its own bin)
HELD = np.array([0, .05, .2])                           # ... of what rings on
NS, NH = len(STRUCK) + 1, len(HELD) + 1
LONGEST = 16
SHAPE = dict(power=.5, top=2, heldpower=.8)     # how a note weighs (chord_shapes.py); counting a struck note as an event, whatever its length, did not help


def roles(tones):
    r = [OUT] * 12
    for i in tones:
        r[i] = EXT
    r[0] = ROOT
    for i in (3, 4):
        if i in tones and not (i == 3 and 4 in tones):
            r[i] = THIRD
    for i in ((7,) if 7 in tones else (6,) if 6 in tones else (8,)):
        if i in tones:
            r[i] = FIFTH
    for i in ((10, 11) if 10 in tones or 11 in tones else (9,)):
        if i in tones:
            r[i] = SEVENTH
    return r


ROLES = np.array([roles(q) for q in QUALITIES])          # quality, interval


def read(path):
    return [tuple(map(float, x.split())) for x in open(path)]


def slices(notes, step, origin):
    """Beats (twice as long when faster than 0.3 s) and, per beat, what each note gives: (onset beat, pitch class, midi, weight)."""
    while step < .3:
        step *= 2
    first, last = min(n[0] for n in notes), max(n[1] for n in notes)
    k0, k1 = int(np.floor((first - origin) / step)), int(np.ceil((last - origin) / step))
    edges = origin + step * np.arange(k0, k1 + 1)
    peak = max(n[3] for n in notes)
    out = [[] for _ in range(k1 - k0)]
    for a, b, midi, level in notes:
        own = int(np.clip(np.searchsorted(edges, a + .1, 'right') - 1, 0, len(out) - 1))     # (struck just before a beat: that beat's)
        high = 1 if midi < 71.5 else (1 + 2 * min(1, max(0, 1.5 - (b - a)))) * (1 + max(0, midi - 72) / 12)
        w, v = (level / peak) ** SHAPE['power'] / high, (level / peak) ** SHAPE['heldpower'] / high
        for s in range(int(np.clip(np.searchsorted(edges, a, 'right') - 1, 0, len(out) - 1)), len(out)):
            if edges[s] >= b:
                break
            lo, hi = max(a, edges[s]), min(b, edges[s + 1])
            if hi > lo:
                mid = (lo + hi) / 2 - a
                ring = (hi - lo) * (.4 + .6 * np.exp(-mid / 1.5))
                out[max(s, own)].append((own, int(round(midi)) % 12, midi, w * ring / step, v * ring / step))
    return edges, out


def segment(out, a, longest):
    """For the segments a..a+L-1 (L = 1..longest): bins (L, 12) of struck and held, the bass's pitch class, and how much sounds."""
    struck, held, low = np.zeros(12), np.zeros(12), collections.defaultdict(float)
    for s in range(a, min(len(out), a + longest)):
        for own, pc, midi, w, v in out[s]:
            if own >= a:
                struck[pc] += w
                low[round(midi)] += v
            else:
                held[pc] += v
                low[round(midi)] += .3 * v
        new, old = (struck, held) if struck.max() > 0 else (held, struck)      # (nothing new: what rings is the chord)
        top = max(np.sort(new)[-SHAPE['top']:].mean(), .5 * old.max())
        if top <= 0:
            yield s, None, None, -1, 0
            continue
        ks = np.where(new > 0, 1 + np.searchsorted(STRUCK[1:], new / top, 'right'), 0)
        kh = np.where(old > 0, 1 + np.searchsorted(HELD[1:], old / top, 'right'), 0)
        big = max(low.values())
        bass = min(m for m, w in low.items() if w >= .15 * big) % 12
        yield s, ks, kh, bass, struck.sum() + held.sum()


def random_takes(rng, count):
    """Random progressions from true notes, as chord_names.cpp plays them: not a guitar's voicings."""
    for _ in range(count):
        notes, ref, t = [], [], 0.0
        melody, inverted, odd = rng.random() < .4, rng.random() < .4, rng.random() < .15      # (odd: chords of a beat and a half too)
        for _ in range(12):
            q = QUALITIES[int(rng.choice(len(QUALITIES), p=RANDOM_P))]
            root, d = int(rng.integers(12)), float(rng.choice([1, 1, 1.5, 2, 2] if odd else [1, 1, 2, 2, 2]))
            no5 = len(q) >= 5 and rng.random() < .35
            low = int(rng.choice(q[1:])) if inverted and rng.random() < .6 else 0
            for i in q:
                if i == 7 and no5 and low != 7:
                    continue
                if rng.random() < .04:
                    continue
                midi = (36 if i == low else 48) + (root + i) % 12 + (12 if i != low and rng.random() < .4 else 0)
                a = t + rng.uniform(0, .03)
                ring = rng.uniform(.8, 1.1) if rng.random() < .7 else rng.uniform(1.1, 1.8)
                notes.append((a, t + d * ring, midi, 10 ** (rng.uniform(-10, 0) / 20)))
                if rng.random() < .3 and d > 1:
                    notes.append((a + d / 2, t + d, midi, 10 ** (rng.uniform(-10, 0) / 20)))
            if rng.random() < .02:                                          # a wrong note
                notes.append((t + rng.uniform(0, d / 2), t + d, int(rng.integers(48, 84)), 10 ** (rng.uniform(-14, -3) / 20)))
            if melody:
                m = t
                while m < t + d:
                    e = .25 * rng.integers(1, 3)
                    notes.append((m, m + e * .95, 72 + int(rng.choice([0, 2, 4, 5, 7, 9, 11])), rng.uniform(.3, .9)))
                    m += e
            ref.append((t, t + d, (root, (root + low) % 12, frozenset(q))))
            t += d
        yield notes, ref, (.5, 0.0)


COMMON = [[0, 4, 7], [0, 3, 7], [0, 4, 7, 10], [0, 4, 7, 11], [0, 3, 7, 10], [0, 5, 7], [0, 3, 6, 10], [0, 3, 6, 9], [0, 4, 7, 9], [0, 4, 7, 14], [0, 4, 7, 10, 14], [0, 4, 7, 11, 14],
          [0, 3, 7, 10, 14], [0, 7]]
RARE = [[0, 4, 7, 10, 14, 21], [0, 4, 10, 21], [0, 4, 7, 10, 21], [0, 3, 7, 10, 14, 17], [0, 3, 7, 10, 17], [0, 4, 7, 10, 15], [0, 4, 7, 10, 13], [0, 4, 8, 10], [0, 4, 6, 10],
        [0, 4, 7, 11, 14, 18], [0, 4, 7, 11, 18], [0, 4, 7, 11, 14, 21], [0, 4, 7, 11, 21], [0, 5, 7, 10, 14], [0, 4, 7, 10, 20], [0, 4, 7, 10, 18], [0, 3, 7, 9, 14],
        [0, 3, 7, 10, 14, 21], [0, 4, 8, 11], [0, 3, 7, 17], [0, 4, 7, 17]]


def named_takes(rng, count, kinds, melody=False, wrong=0.0):
    """chord_names.cpp's progressions: every chord equally likely, changing on weak beats as often as on strong ones."""
    for _ in range(count):
        notes, ref, t = [], [], 0.0
        for _ in range(8):
            q, root, d = kinds[int(rng.integers(len(kinds)))], int(rng.integers(12)), max(1.0, .5 * rng.integers(1, 5))
            no5 = len(q) >= 5 and rng.random() < .35
            for i in q:
                if i == 7 and no5 or rng.random() < wrong:
                    continue
                midi = 36 + root if i == 0 else 48 + (root + i) % 12 + (12 if rng.random() < .4 else 0)
                notes.append((t + rng.uniform(0, .03), t + d * rng.uniform(.8, 1.1), midi + 12 * (i > 12 and midi < 56), 10 ** (rng.uniform(-8, 0) / 20)))
            if rng.random() < wrong:
                notes.append((t, t + d * .7, int(rng.integers(60, 84)), .4))
            m = t
            while melody and m < t + d:
                e = .25 * rng.integers(1, 3)
                notes.append((m, m + e * .95, 72 + int(rng.choice([0, 2, 4, 5, 7, 9, 11])), rng.uniform(.4, 1)))
                m += e
            ref.append((t, t + d, (root, root, frozenset(i % 12 for i in q))))
            t += d
        yield notes, ref, (.5, 0.0)


RANDOM_P = np.array([8, 7, 6, 5, 6, 2, 2, 1.5, 1, 2, 2, 1.5, 2, 1.5, 3, 2, 1.5, 2, 2, 2, 1] + [.7] * (len(QUALITIES) - 21))
RANDOM_P /= RANDOM_P.sum()


def nearest(c):
    """The quality whose tones are the annotated chord's (a fifth may differ), or None."""
    want = set(c[2])
    for k, q in enumerate(QUALITIES):
        if set(q) == want or set(q) | {7} == want | {7} and 6 not in want and 8 not in want:
            return k
    return None


def learn(data, weight, beats):
    """Tables of log chances against what any pitch class does on average: level[role, struck bin, held bin], bass[role]. Of single beats, or of whole chords."""
    level, bass = np.zeros((6, NS, NH)), np.full(6, 1.0)
    for (notes, ref, g), wt in zip(data, weight):
        edges, out = slices(notes, *g)
        for s, e, c in ref:
            if c is None:
                continue
            a = int(np.clip(np.round((s - edges[0]) / (edges[1] - edges[0])), 0, len(out) - 1))
            b = int(np.clip(np.round((e - edges[0]) / (edges[1] - edges[0])), a + 1, len(out)))
            r = np.array(roles(c[2]))[(np.arange(12) - c[0]) % 12]
            for x in (range(a, b) if beats else [a]):
                for _, ks, kh, low, _ in segment(out, x, 1 if beats else b - a):
                    pass
                if ks is not None:
                    np.add.at(level, (r, ks, kh), wt)
                    bass[r[low]] += wt
    chance = (level.sum(0) + .1) / (level.sum() + .1 * NS * NH)
    level += 15 * chance              # (where there were few examples: says little)
    return np.log(level / level.sum((1, 2), keepdims=True) / chance), np.log(bass / bass.sum() * np.array([12, 12, 12, 6, 4, 2.4]))


INV = (np.arange(12)[None] - np.arange(12)[:, None]) % 12             # root, pc -> interval
R = ROLES[:, INV]                                                      # quality, root, pc -> role
SIZE = np.array([len(q) for q in QUALITIES])


DIATONIC = np.array([[(pc - k) % 12 in (0, 2, 4, 5, 7, 9, 11) for pc in range(12)] for k in range(12)])
TONES = np.array([[[(pc - r) % 12 in q for pc in range(12)] for r in range(12)] for q in QUALITIES])     # quality, root, pc


def outside(out):
    """Tones of each chord outside the take's key, as far as the take keeps to one: (quality, root)."""
    sound = np.zeros(12)
    for s in out:
        for _, pc, _, w, v in s:
            sound[pc] += v
    sound /= sound.sum() + 1e-9
    inside = DIATONIC @ sound
    k = int(inside.argmax())
    sure = np.clip((inside[k] - .8) / .15, 0, 1)
    cost = np.where(DIATONIC[k], 0, 1.0)
    cost[(k + 8) % 12] = .5                     # the relative minor's leading tone: its dominant is at home
    return sure * (TONES * cost).sum(-1)


def scores(table, seg, w, kind):
    _, ks, kh, low, _ = seg
    level, bass = table
    prior = -w['size' + kind] * SIZE - w['rare' + kind] * (np.arange(len(QUALITIES)) >= 23) - w['plain' + kind] * (np.arange(len(QUALITIES)) >= 2)
    return level[:, ks, kh][R, np.arange(12)].sum(-1) + w['bass' + kind] * bass[R[:, :, low]] + prior[:, None]


def chords(notes, g, model, w):
    """Beat by beat first (Viterbi, a cost per change), then each stretch read whole."""
    edges, out = slices(notes, *g)
    T = len(out)
    total = np.array([sum(x[4] for x in s) for s in out])
    quiet = .02 * np.quantile(total[total > 0], .9)
    N = len(QUALITIES) * 12
    far = outside(out)
    path, back, score = np.full(T, -1), np.zeros((T, N), int), np.zeros(N)
    k0 = int(round((edges[0] - g[1]) / (edges[1] - edges[0])))         # beats from a downbeat
    for t in range(T):
        seg = next(segment(out, t, 1))
        e = np.zeros(N) if total[t] <= quiet or seg[1] is None else (scores(model['beat'], seg, w, '1') - w['key1'] * far).ravel()
        top = int(score.argmax())
        change = score[top] - w['cost'] - (w['off'] if (k0 + t) % 2 else w['half'] if (k0 + t) % 4 else 0)
        stay = score >= change
        back[t] = np.where(stay, np.arange(N), top)
        score = np.where(stay, score, change) + e
    k = int(score.argmax())
    for t in range(T - 1, -1, -1):
        path[t] = k if total[t] > quiet else -1
        k = back[t, k]
    cuts = [t for t in range(T) if t == 0 or path[t] != path[t - 1]] + [T]
    runs = [(a, b) for a, b in zip(cuts, cuts[1:]) if path[a] >= 0]

    def whole(a, b):
        for seg in segment(out, a, b - a):
            pass
        s = scores(model['whole'], seg, w, '2') - w['key2'] * far
        i = int(s.argmax())
        return s.flat[i], (i % 12, int(seg[3]), frozenset(QUALITIES[i // 12]))
    named = [(a, b, *whole(a, b)) for a, b in runs]
    i = 0
    while i + 1 < len(named):                 # (the same chord twice is one chord)
        x, y = named[i], named[i + 1]
        if x[1] == y[0] and (x[3][0], x[3][2]) == (y[3][0], y[3][2]):
            named[i:i + 2] = [(x[0], y[1], *whole(x[0], y[1]))]
        else:
            i += 1
    # a bass that is no chord tone is named by its chord alone
    return [(edges[a], edges[b], (c[0], c[1] if (c[1] - c[0]) % 12 in c[2] else c[0], c[2])) for a, b, _, c in named]


START = dict(size1=.5, size2=.5, rare1=1.0, rare2=1.0, plain1=.3, plain2=.3, bass1=1.0, bass2=1.0, cost=6.0, half=0.0, off=0.0, key1=0.0, key2=0.0)
MOST_OFF = 6.0
NAMED = [('common', COMMON, False, 0.0), ('melody', COMMON, True, 0.0), ('rare', RARE, False, 0.0), ('wrong', COMMON, False, .1)]
FLOOR = {('random', 'root'): 0.878, ('random', 'triad'): 0.856, ('random', 'full'): 0.741, ('random', 'exact'): 0.712, ('random', 'change'): 0.931, ('common', 'root'): 0.997, ('common', 'triad'): 0.998, ('common', 'full'): 0.982, ('common', 'exact'): 0.977, ('common', 'change'): 0.988, ('melody', 'root'): 0.951, ('melody', 'triad'): 0.957, ('melody', 'full'): 0.807, ('melody', 'exact'): 0.803, ('melody', 'change'): 0.913, ('rare', 'root'): 0.906, ('rare', 'triad'): 0.922, ('rare', 'full'): 0.866, ('rare', 'exact'): 0.866, ('rare', 'change'): 0.998, ('wrong', 'root'): 0.884, ('wrong', 'triad'): 0.831, ('wrong', 'full'): 0.734, ('wrong', 'exact'): 0.729, ('wrong', 'change'): 0.981}          # what the reader before this one gets on these: not to fall below
SEARCH = ['heard tune', 'true tune', 'random'] + [n[0] for n in NAMED]
POOL = {}


def one(job):
    key, i, w = job
    notes, ref, g = POOL[key][i]
    return gs.score_chords(ref, chords(notes, g, POOL['model'], w))


def measure(pool, keys, w):
    res = {}
    jobs = [(k, i, w) for k in keys for i in range(len(POOL[k]))]
    got = pool.map(one, jobs, chunksize=2)
    for k in keys:
        res[k] = gs.line(sum((g for g, j in zip(got, jobs) if j[0] == k), collections.Counter()))
    return res


def show(name, res):
    print(name)
    for k, v in res.items():
        print(f'   {k:14s}', '  '.join(f'{m} {100 * x:5.1f}' for m, x in v.items()), flush=True)


def write_header(path, model, w):
    f = lambda x: f'{x:.3f}f'
    rows = ['// Made by tools/polyphonic/research/fit_chords.py: do not edit.', '#pragma once', '', 'namespace polyphonic', '{', 'namespace chordModel', '{',
            '// Log chances against what any pitch class does on average: [role][struck bin][held bin], roles root, third, fifth, seventh, extension, outside']
    rows += [f'constexpr double kStruckEdges[{NS - 1}] = {{{", ".join(map(str, STRUCK))}}}; // bins: how far above 0 against the two strongest',
             f'constexpr double kHeldEdges[{NH - 1}] = {{{", ".join(map(str, HELD))}}};']
    for k, v in model.items():
        name = k.capitalize()
        rows.append(f'constexpr float k{name}Level[6][{NS}][{NH}] = {{')
        rows += ['    {' + ', '.join('{' + ', '.join(f(x) for x in h) + '}' for h in r) + '},' for r in v[0]]
        rows += ['};', f'constexpr float k{name}Bass[6] = {{' + ', '.join(f(x) for x in v[1]) + '};']
    for k, v in w.items():
        rows.append(f'constexpr double k{k[0].upper() + k[1:]} = {v:.4f};')
    path.write_text('\n'.join(rows + ['} // namespace chordModel', '} // namespace polyphonic', '']))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--work', required=True)
    p.add_argument('--search', action='store_true')
    p.add_argument('--random', type=float, default=.5, help='weight of the random chords in the tables')
    p.add_argument('--sweep', action='store_true', help='the key, at several weights')
    p.add_argument('--held', action='store_true')
    a = p.parse_args()
    names = gs.takes(a.data, 'comp')
    info = {n: gs.annotations(a.data, n) for n in names}
    for n in names:
        ref = [(s, e, gs.parse(v)) for s, e, v in info[n][1][1]]
        which = gs.split_of(n)
        g = gs.grid(info[n][2])
        POOL.setdefault('heard ' + which, []).append((read(Path(a.work, 'notes-mic', n + '.txt')), ref, g))
        POOL.setdefault('true ' + which, []).append((read(Path(a.work, 'truth', n + '.txt')), ref, g))
    POOL['random'] = list(random_takes(np.random.default_rng(1), 60))
    for k, kinds, melody, wrong in NAMED:
        POOL[k] = list(named_takes(np.random.default_rng(7), 50, kinds, melody, wrong))
    fit = POOL['heard tune'] + POOL['true tune'] + list(random_takes(np.random.default_rng(2), 400))
    weight = [1.0] * len(POOL['heard tune']) + [.5] * len(POOL['true tune']) + [a.random] * 400
    POOL['model'] = dict(beat=learn(fit, weight, True), whole=learn(fit, weight, False))
    w = dict(START)
    with Pool(20) as pool:
        res = measure(pool, SEARCH, w)
        show('start', res)
        goal = lambda r: sum(c * (r[k]['root'] + r[k]['triad'] + r[k]['full'] + r[k]['exact'] + .5 * r[k]['bass'] + .5 * r[k]['change'])
                             for k, c in (('heard tune', 1), ('true tune', .5), ('random', .5))) \
            - sum(8 * max(0, floor - r[s][k]) for (s, k), floor in FLOOR.items())
        if a.sweep:
            w = dict(START, **{k: v for k, v in json.load(open(Path(a.work, 'chords-fit.json')))['w'].items()})
            for k1, k2 in itertools.product((0, .2, .5, 1), (0, .3, .8, 1.5)):
                r = measure(pool, ['heard tune', 'true tune', 'common', 'rare'], dict(w, key1=k1, key2=k2))
                print(k1, k2, '  '.join(f"{k}: " + ' '.join(f'{100 * r[k][m]:.1f}' for m in ('root', 'triad', 'full', 'exact', 'change')) for k in r), flush=True)
            sys.exit()
        if a.search:
            best = goal(res)
            steps = dict(size1=[.2, .4], size2=[.2, .5], rare1=[.3, .7], rare2=[.3, .7], plain1=[.2, .5], plain2=[.2, .5], bass1=[.4], bass2=[.3, .6], cost=[1.5, 4], half=[1, 3], off=[1, 3], key1=[.3], key2=[.3])
            order = np.random.default_rng(3)
            for turn in range(6):
                moved = False
                # (and a few jumps: one knob at a time sticks where two have to move together)
                for _ in range(40):
                    t = {k: max(0.0, v + float(order.normal()) * steps[k][-1] / (1 + turn)) if order.random() < .5 else v for k, v in w.items()}
                    t['off'] = min(t['off'], MOST_OFF)
                    r = measure(pool, SEARCH, t)
                    if goal(r) > best + 1e-4:
                        best, w, res, moved = goal(r), t, r, True
                for k in w:
                    for d in steps[k]:
                        for sign in (1, -1):
                            t = dict(w, **{k: w[k] + sign * d / (1 + turn * .7)})
                            if min(t[x] for x in ('bass1', 'bass2', 'cost', 'half', 'off', 'key1', 'key2')) < 0 or t['off'] > MOST_OFF:
                                continue
                            r = measure(pool, SEARCH, t)
                            if goal(r) > best + 1e-4:
                                best, w, res, moved = goal(r), t, r, True
                print(turn, round(best, 4), {k: round(v, 3) for k, v in w.items()}, flush=True)
                if not moved:
                    break
            show('tuned', res)
        if a.held:
            show('held back', measure(pool, [k + s for k in ('heard ', 'true ') for s in ('song', 'player', 'both')], w))
    model = POOL['model']
    write_header(Path(a.work, 'PolyChordModel.h'), model, w)
    json.dump(dict(w=w, **{k: dict(level=v[0].tolist(), bass=v[1].tolist()) for k, v in model.items()}), open(Path(a.work, 'chords-fit.json'), 'w'))
    for k, v in model.items():
        print(k, 'level against chance, per role, struck bins, nothing held'); print(np.round(v[0][:, :, 0], 1)); print('bass', np.round(v[1], 2))
