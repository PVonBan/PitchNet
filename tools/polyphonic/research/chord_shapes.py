"""Which weighing of a note tells chord tones best (fit_chords.SHAPE): names given the right stretches, tuning takes, a player left out at a time."""
import argparse, collections, itertools, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import evaluate_guitarset as gs
import fit_chords as fc

p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--work', required=True); a = p.parse_args()
names = [n for n in gs.takes(a.data, 'comp') if gs.split_of(n) == 'tune']
SETS = {}
for folder in ('truth', 'notes-mic'):
    for n in names:
        _, ch, beats = gs.annotations(a.data, n)
        SETS.setdefault(folder, []).append((n[:2], (fc.read(Path(a.work, folder, n + '.txt')), [(s, e, gs.parse(v)) for s, e, v in ch[1]], gs.grid(beats))))
RANDOM = list(fc.random_takes(np.random.default_rng(2), 80))
W = dict(fc.START, size2=.8, plain2=.8, bass2=.7)


def named(model, take):
    notes, ref, g = take
    edges, out = fc.slices(notes, *g)
    got = collections.Counter()
    for s, e, c in ref:
        if c is None:
            continue
        x = int(np.clip(round((s - edges[0]) / (edges[1] - edges[0])), 0, len(out) - 1)); y = int(np.clip(round((e - edges[0]) / (edges[1] - edges[0])), x + 1, len(out)))
        for seg in fc.segment(out, x, y - x):
            pass
        if seg[1] is None:
            continue
        i = int(fc.scores(model, seg, W, '2').argmax())
        r = gs.same(c, (i % 12, int(seg[3]), frozenset(fc.QUALITIES[i // 12])))
        got.update(t=e - s, root=(e - s) * r[0], full=(e - s) * r[2], bass=(e - s) * r[3])
    return got


def run(shape):
    fc.SHAPE.update(shape)
    res = []
    sums = collections.defaultdict(collections.Counter)
    for player in ('00', '01', '02', '03'):
        rest = [t for f in SETS for q, t in SETS[f] if q != player]
        model = fc.learn(rest + RANDOM, [1] * len(rest) + [.5] * len(RANDOM), False)
        for f in SETS:
            for q, t in SETS[f]:
                if q == player:
                    sums[f].update(named(model, t))
    for t in fc.random_takes(np.random.default_rng(5), 40):
        sums['random'].update(named(model, t))
    return shape, {f: [round(100 * float(s[k] / s['t']), 1) for k in ('root', 'full', 'bass')] for f, s in sums.items()}


if __name__ == '__main__':
    grid = [dict(power=x, tau=t, top=n, heldpower=h) for x in (.25, .5, .8) for t in (0, .05, .12, .3) for n in (1, 2, 3) for h in (.8,)]
    with Pool(20) as pool:
        res = pool.map(run, grid, chunksize=1)
    for s, r in sorted(res, key=lambda v: -(v[1]['notes-mic'][0] + 2 * v[1]['notes-mic'][1] + .5 * v[1]['truth'][0] + v[1]['truth'][1] + v[1]['random'][1])):
        print(s, r)
