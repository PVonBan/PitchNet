"""What fit_chords.py's reader still gets wrong on the tuning takes: names given the right stretches, by what was played, and the best any name could do."""
import argparse, collections, json
from pathlib import Path
import numpy as np
import evaluate_guitarset as gs
import fit_chords as fc

p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--work', required=True); a = p.parse_args()
fit = json.load(open(Path(a.work, 'chords-fit.json')))
model = {k: (np.array(fit[k]['level']), np.array(fit[k]['bass'])) for k in ('beat', 'whole')}
for folder in ('truth', 'notes-mic'):
    wrong, tot = collections.Counter(), collections.Counter()
    for n in gs.takes(a.data, 'comp'):
        if gs.split_of(n) != 'tune':
            continue
        notes = fc.read(Path(a.work, folder, n + '.txt'))
        _, ch, beats = gs.annotations(a.data, n)
        edges, out = fc.slices(notes, *gs.grid(beats))
        for s, e, v in ch[1]:
            c = gs.parse(v)
            if c is None:
                continue
            x = int(np.clip(round((s - edges[0]) / (edges[1] - edges[0])), 0, len(out) - 1)); y = int(np.clip(round((e - edges[0]) / (edges[1] - edges[0])), x + 1, len(out)))
            for seg in fc.segment(out, x, y - x):
                pass
            if seg[1] is None:
                continue
            i = int(fc.scores(model['whole'], seg, fit['w'], '2').argmax())
            d = (i % 12, int(seg[3]), frozenset(fc.QUALITIES[i // 12]))
            r = gs.same(c, d)
            t = e - s
            tot.update(time=t, root=t * r[0], full=t * r[2], bass=t * r[3], can=t * (fc.nearest(c) is not None))
            if not r[2]:
                lev = lambda pc: f'{min(7, int(seg[1][pc]))}'
                missed = [i for i in sorted(c[2]) if (c[0] + i) % 12 not in {(d[0] + k) % 12 for k in d[2]} and i != 7]
                added = [i for i in range(12) if (c[0] + i) % 12 in {(d[0] + k) % 12 for k in d[2]} and i not in c[2] and i != 7]
                wrong[('same root' if d[0] == c[0] else 'other root', 'missed ' + ','.join(f'{i}@{lev((c[0] + i) % 12)}' for i in missed), 'added ' + ','.join(f'{i}@{lev((c[0] + i) % 12)}' for i in added))] += t
    print(folder, {k: round(100 * v / tot['time'], 1) for k, v in tot.items()})
    both = collections.Counter()
    for (r, m, x), t in wrong.items():
        both[(r, 'missed' if len(m) > 7 else '', 'added' if len(x) > 6 else '')] += t
    print('  ', [(k, round(v)) for k, v in both.most_common()])
    for k, t in wrong.most_common(28):
        print(f'   {t:5.0f} s ', *k)
