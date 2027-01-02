"""Does every stroke keep its level when a whole take is moved? GuitarSet takes, each stroke's RMS against the recording's (dB).
  python level_kept.py --data D --work W --model M --old CLI --new CLI [--every 15] [--moves -12,-5,3,12]"""
import argparse, json, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf
import evaluate_guitarset as gs
ap = argparse.ArgumentParser()
for x in ('data', 'work', 'model', 'old', 'new'): ap.add_argument('--' + x, required=True)
ap.add_argument('--every', type=int, default=15); ap.add_argument('--moves', default='-12,-5,3,12'); a = ap.parse_args()
def one(job):
    name, st = job; w = gs.audio(a.data, name, 'mic'); x, r = sf.read(w); x = x if x.ndim == 1 else x.mean(1); out = {}
    on = np.array(sorted(n[0] for n in gs.annotations(a.data, name)[0])); on = on[np.r_[True, np.diff(on) > .06]]
    with tempfile.TemporaryDirectory() as t:
        for which in ('old', 'new'):
            cli = [getattr(a, which), str(w), '--detector', 'learned', '--model', a.model]; j, o = t + '/a.json', t + '/o.wav'
            subprocess.run(cli + ['--json', j], check=True, capture_output=True)
            ids = [i for i, n in enumerate(json.load(open(j))['notes']) if n['active']]
            subprocess.run(cli + ['--out', o] + [z for i in ids for z in ('--edit', f'{i}:{st}:0')], check=True, capture_output=True)
            y = sf.read(o)[0]; y = y if y.ndim == 1 else y.mean(1); d = []
            for s, e in zip(on, np.r_[on[1:], on[-1] + .5]):
                i, k = int((s + .02) * r), int(min(e - .01, s + .6) * r)
                p = [np.sqrt(np.mean(v[i:k] ** 2)) for v in (x, y)] if k - i > .04 * r and k < min(len(x), len(y)) else [0, 0]
                d.append(20 * np.log10(p[1] / p[0]) if min(p) > 1e-4 else np.nan)
            out[which] = np.array(d)
    return name.split('_')[-1], st, out
names = gs.takes(a.data)[::a.every]; moves = [int(m) for m in a.moves.split(',')]
with ThreadPoolExecutor(8) as pool: R = list(pool.map(one, [(n, m) for n in names for m in moves]))
q = lambda v: f'median off {np.nanmedian(np.abs(v)):.2f}, worst tenth {np.nanpercentile(np.abs(v), 90):.2f}, over 3 dB {100 * np.nanmean(np.abs(v[~np.isnan(v)]) > 3):.0f} %'
for kind in ('comp', 'solo'):
    for st in moves:
        for which in ('old', 'new'):
            rows = [o[which] for k, s, o in R if k == kind and s == st]; step = np.concatenate([np.diff(v) for v in rows])
            print(f'{kind} {st:+d} {which}: {q(np.concatenate(rows))}; stroke to stroke {np.nanmedian(np.abs(step)):.2f}, worst tenth {np.nanpercentile(np.abs(step), 90):.2f}')
