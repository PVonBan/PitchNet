"""The note decoder's thresholds (Params::decodeOn, decodeKeep, decodeOnset) on GuitarSet's tuning takes and on every third mixture of a hard corpus.
  python decode_sweep.py --data D --cli CLI --model M --work W --corpus HARD"""
import argparse, itertools, json, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf
import evaluate_guitarset as gs
ap = argparse.ArgumentParser()
for x in ('data', 'cli', 'model', 'work', 'corpus'): ap.add_argument('--' + x, required=True)
ap.add_argument('--grid', default='0.65,0.75,0.85/0.3,0.4,0.5/0.45,0.55,0.65,0.75,0.85'); a = ap.parse_args()
W = Path(a.work, 'sweep'); W.mkdir(exist_ok=True); tag = Path(a.model).stem
run = lambda c: subprocess.run(list(map(str, c)), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
takes = [(n, gs.audio(a.data, n, 'mic'), gs.annotations(a.data, n)[0], n.split('_')[-1]) for n in gs.takes(a.data) if gs.split_of(n) == 'tune'][::1]
takes = [t for i, t in enumerate(takes) if t[3] == 'comp' and i % 4 < 2 or t[3] == 'solo' and i % 8 < 2]
for f in sorted(Path(a.corpus).glob('*.npz'))[::3]:
    m = json.load(open(str(f)[:-4] + '.json')); w = W / (f.stem + '.wav')
    if not w.exists(): sf.write(w, np.load(f)['mix'], 44100, subtype='FLOAT')
    takes.append((f.stem, w, [(n['onset'], n['offset'], n['midi']) for n in m['notes']], 'band' if m['kind'] == 'band' else 'hard'))
with ThreadPoolExecutor(10) as pool:
    def ev(t):
        e = W / f'{t[0]}-{tag}.ev'
        if not e.exists(): run([a.cli, t[1], '--detector', 'learned', '--model', a.model, '--notes-only', '--dump-evidence', e])
    list(pool.map(ev, takes)); rows = []
    for on, keep, onset in itertools.product(*[list(map(float, g.split(','))) for g in a.grid.split('/')]):
        def one(t):
            with tempfile.NamedTemporaryFile(suffix='.json') as j:
                run([a.cli, t[1], '--detector', 'learned', '--evidence', W / f'{t[0]}-{tag}.ev', '--notes-only', '--json', j.name, '--decode', f'{on},{keep},{onset}'])
                d = json.load(open(j.name))
            h = d['hop'] / d['sampleRate']
            return t[3], gs.score_notes(t[2], [(q['start'] * h, (q['end'] + 1) * h, 69 + 12 * np.log2(np.median(q['f0']) / 440)) for q in d['notes'] if q['active'] and q['f0']])
        s = {}
        for k, v in pool.map(one, takes): s[k] = s.get(k, 0) + np.array(v)
        f = {k: 200 * v[0] / (v[1] + v[2]) for k, v in s.items()}
        rows.append((f['comp'] + .5 * f['solo'] + .5 * f['hard'] + .5 * f['band'], (on, keep, onset), {k: (round(f[k], 1), round(100 * v[0] / v[1], 1), round(100 * v[0] / v[2], 1)) for k, v in s.items()}))
rows.sort(key=lambda r: -r[0])
for r in [x for x in rows if x[1] == (.75, .4, .55)] + rows[:12]: print(r[1], ' '.join(f'{k} F1 {v[0]} ({v[1]}/{v[2]})' for k, v in r[2].items()))
