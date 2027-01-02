"""Settings of the chord reader (an environment variable of a trial build) on GuitarSet, splits apart.
  python chord_sweep.py --data D --work W --suffix=-look --tracker ct --var REP --settings "0;0.5,0,0.8,1,3,0,2;..." [--splits tune] [--times 6]"""
import argparse, collections, os
from pathlib import Path
import evaluate_guitarset as gs
ap = argparse.ArgumentParser()
for x in ('data', 'work', 'tracker', 'var', 'settings'): ap.add_argument('--' + x, required=True)
ap.add_argument('--suffix', default=''); ap.add_argument('--splits', default='tune'); ap.add_argument('--jobs', type=int, default=20); a = ap.parse_args()
names = [n for n in gs.takes(a.data, 'comp')]; info = {n: gs.annotations(a.data, n) for n in names}; rows = []
for s in a.settings.split(';'):
    os.environ[a.var] = s
    got = gs.track(a, [(Path(a.work, 'notes-mic' + a.suffix, n + '.txt'), *gs.grid(info[n][2])) for n in names])
    t = collections.defaultdict(collections.Counter)
    for n, c in zip(names, got): t[gs.split_of(n)].update(gs.score_chords([(x, y, gs.parse(v)) for x, y, v in info[n][1][1]], c))
    for k in ('song', 'player', 'both'): t['held'].update(t[k])
    rows.append((s, {k: {m: 100 * x for m, x in gs.line(v).items() if m in ('root', 'triad', 'full', 'bass', 'change')} for k, v in t.items()}))
for k in a.splits.split(','):
    print('==', k)
    for s, v in sorted(rows, key=lambda r: -sum(r[1][k].values())): print(f'  {s:34}', ' '.join(f'{m} {x:.1f}' for m, x in v[k].items()), f' sum {sum(v[k].values()):.1f}')
