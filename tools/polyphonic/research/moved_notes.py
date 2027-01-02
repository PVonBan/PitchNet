"""Notes moved against the same instrument's real notes at the pitch they are moved to: TinySOL (14 orchestral instruments, three loudnesses, CC BY 4.0).
  python moved_notes.py SETS/tinysol --cli polyphonic_cli [--holds 1,.5,0] [--shifts -12,-5,-2,2,5,12] [--extra "..."] [--keep DIR]
Every note of an instrument at one loudness, one after another, is one take, as the editor would have it; each is moved and laid beside the recorded note of
the pitch it lands on. Two recorded notes differ too: `another` is the real note a semitone beside the target against the target.
  tone    its partials' levels, 1 to 15, against the real note's (dB, mean of the absolute differences, louder partials count more)
  bright  how much brighter it is (dB between the upper and lower partials; + too bright)
  breath  the sound between the partials against the real note's (dB)
  level   against the level it had
  start   how much longer its attack takes than the unmoved note's (ms)
  flutter how much more its level trembles than the unmoved note's (dB)"""
import argparse, collections, io, json, os, re, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf
from note_sound import look, against
ap = argparse.ArgumentParser(); ap.add_argument('root'); ap.add_argument('--cli', required=True); ap.add_argument('--holds', default='1'); ap.add_argument('--shifts', default='-12,-5,-2,2,5,12'); ap.add_argument('--extra', default=''); ap.add_argument('--keep'); ap.add_argument('--jobs', type=int, default=8); ap.add_argument('--only'); a = ap.parse_args()
SR, LONG, GAP = 44100, 1.6, .35
hz = lambda m: 440 * 2 ** ((m - 69) / 12)
import pyarrow.parquet as pq
by = collections.defaultdict(dict)
for f in sorted(Path(a.root, 'data').glob('*.parquet')):
    for b in pq.ParquetFile(f).iter_batches(64):
        for r in b.to_pylist():
            m = re.search(r'-([A-G]#?)(\d)-(pp?|m[pf]|ff?)-', os.path.basename(r['path']))
            if not m or a.only and not re.search(a.only, r['instrument']): continue
            x, sr = sf.read(io.BytesIO(r['audio']['bytes'])); x = x if x.ndim == 1 else x.mean(1); e = np.abs(x); x = x[max(0, int(np.argmax(e > .05 * e.max())) - 400):][:int(LONG * SR)]
            if len(x) < .9 * SR: continue
            k = int(.05 * SR); x = x.copy(); x[-k:] *= np.linspace(1, 0, k); by[r['instrument'], m[3]].setdefault(12 * (int(m[2]) + 1) + 'C C# D D# E F F# G G# A A# B'.split().index(m[1]), x)


def take(job):
    (inst, loud), notes, hold, shift = job; keys = sorted(notes); step = int((LONG + GAP) * SR); x = np.zeros(step * len(keys) + SR, np.float32)
    for i, m in enumerate(keys): x[i * step + SR // 5:][:len(notes[m])] = notes[m]
    with tempfile.TemporaryDirectory() as t:
        sf.write(f'{t}/x.wav', x * .7 / np.abs(x).max(), SR, subtype='FLOAT'); run = lambda *c: subprocess.run([a.cli, f'{t}/x.wav', '--take-background', '--hold', str(hold), *a.extra.split(), *map(str, c)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        run('--json', f'{t}/n.json', '--notes-only'); d = json.load(open(f'{t}/n.json')); h = d['hop'] / SR
        mine = [(k, n) for k, n in enumerate(d['notes']) if n['active'] and n['f0']]; ok = set()
        for k, n in mine:
            i = int(n['start'] * h / (step / SR) + .15)
            if i < len(keys) and abs(69 + 12 * np.log2(np.median(n['f0']) / 440) - keys[i]) < 1 and (n['end'] - n['start']) * h > .9: ok.add(i)
        run('--out', f'{t}/y.wav', *sum((['--edit', f'{k}:{shift}'] for k, _ in mine), [])); y, _ = sf.read(f'{t}/y.wav'); y = y if y.ndim == 1 else y.mean(1)
    if a.keep: sf.write(f'{a.keep}/{inst}-{loud}-{shift}-{hold}.wav'.replace(' ', '_'), y, SR)
    out = []
    for i in sorted(ok):
        m = keys[i]; real = notes.get(m + shift)
        if real is None: continue
        q, p, was = look(real, m + shift), look(y[i * step + SR // 5:][:step - SR // 4], m + shift), look(notes[m], m)
        if p is None or q is None or was is None: continue
        g = 20 * np.log10(.7 / np.abs(x).max()); o = notes.get(m + shift + 1); o = look(o, m + shift + 1) if o is not None else None
        out.append((*against(p, q), p[4] - was[4] - g, p[2] - was[2], p[3] - was[3], against(o, q)[0] if o else np.nan, 1200 * np.log2(p[5] / was[5]) - 100 * shift))
    return inst, hold, shift, out


jobs = [(k, n, float(h), int(s)) for k, n in by.items() if len(n) > 5 for h in a.holds.split(',') for s in a.shifts.split(',')]
with ThreadPoolExecutor(a.jobs) as pool: R = list(pool.map(take, jobs))
T = collections.defaultdict(list)
for inst, hold, shift, rows in R:
    for g in ((inst, hold, 'all'), ('all', hold, shift), ('all', hold, 'all')): T[g] += rows
print(f"{'':34s} notes   tone (another)  bright  breath   level   start flutter  cents")
for g in sorted(T, key=str):
    v = np.array(T[g])
    if len(v): print(f'{g[0]:20s} hold {g[1]:<4g} {str(g[2]):>4s} {len(v):6d}  {np.median(v[:, 0]):5.1f} ({np.nanmedian(v[:, 6]):4.1f})   {np.median(v[:, 1]):+6.1f}  {np.median(v[:, 2]):+6.1f}  {np.median(v[:, 3]):+6.1f}  {np.median(v[:, 4]):+6.1f} {np.median(v[:, 5]):+6.2f}  {np.median(np.abs(v[:, 7])):5.1f}')
