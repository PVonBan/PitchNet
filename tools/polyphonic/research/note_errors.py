"""What is still wrong with the notes on GuitarSet's tuning takes: missed and false ones by their kind.   python note_errors.py --data D --work W --suffix=-real1"""
import argparse, collections
from pathlib import Path
import numpy as np, mir_eval
import evaluate_guitarset as gs
p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--work', required=True); p.add_argument('--suffix', default=''); a = p.parse_args()
hz = lambda m: 440 * 2 ** ((np.asarray(m) - 69) / 12)
for kind in ('comp', 'solo'):
    miss, false, n, m_, late, short = collections.Counter(), collections.Counter(), 0, 0, [], []
    for name in gs.takes(a.data, kind):
        if gs.split_of(name) != 'tune': continue
        r = np.array(gs.annotations(a.data, name)[0]); e = np.array([list(map(float, x.split()))[:3] for x in open(Path(a.work, 'notes-mic' + a.suffix, name + '.txt'))])
        k = mir_eval.transcription.match_notes(r[:, :2], hz(r[:, 2]), e[:, :2], hz(e[:, 2]), offset_ratio=None)
        R, E = {i for i, _ in k}, {j for _, j in k}; n += len(r); m_ += len(e); late += [e[j, 0] - r[i, 0] for i, j in k]
        def what(x, others, used):
            over = [(j, o) for j, o in enumerate(others) if min(x[1], o[1]) - max(x[0], o[0]) > .02 or abs(o[0] - x[0]) < .15]
            same = [(j, o) for j, o in over if abs(o[2] - x[2]) < .7]
            if any(j not in used and abs(o[0] - x[0]) < .15 for j, o in same): return 'the start 50 to 150 ms off'
            if same: return 'same key sounding: a stroke missed or added'
            if any(abs(o[2] - x[2]) < 1.5 and j not in used and abs(o[0] - x[0]) < .05 for j, o in over): return 'a semitone off'
            if any(abs(abs(o[2] - x[2]) - s) < .6 for _, o in over for s in (12, 19, 24)): return 'octave or twelfth of one that sounds'
            return 'nothing like it' + (', under 80 ms long' if x[1] - x[0] < .08 else '')
        for i, x in enumerate(r):
            if i not in R: miss[what(x, e, E)] += 1
        for j, x in enumerate(e):
            if j not in E: false[what(x, r, R)] += 1
    print(f'{kind}: {n} played, {m_} reported; matched ones start {1000 * np.median(late):.0f} ms after the annotation (middle half {1000 * np.percentile(late, 25):.0f} to {1000 * np.percentile(late, 75):.0f})')
    for t, c, d in (('missed', miss, n), ('false', false, m_)):
        print('  ', t, f'{100 * sum(c.values()) / d:.1f} %:', '; '.join(f'{k} {100 * v / d:.1f}' for k, v in c.most_common()))
