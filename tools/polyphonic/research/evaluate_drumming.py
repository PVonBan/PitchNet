"""The drum hit finder on real drumming: E-GMD (Callender et al. 2020, CC BY 4.0), drummers on an electronic kit, its recordings of many kits with the MIDI beside them.
  python evaluate_drumming.py SETS/egmd --cli hit_cli [--how=--any]
Strokes within 15 ms of each other are one hit; one counts as found within 25 ms. Quiet: MIDI velocity under 30."""
import argparse, glob, io, subprocess, tempfile
import mido, numpy as np, pyarrow.parquet as pq, soundfile as sf
from math import gcd
from scipy.signal import resample_poly
ap = argparse.ArgumentParser(); ap.add_argument('root'); ap.add_argument('--cli', required=True); ap.add_argument('--how', default=''); ap.add_argument('--dump', help='folder for the candidates of --how=--features: two halves with no performance and no kit in common'); ap.add_argument('--half', help='a or b: only that half'); a = ap.parse_args()
import hashlib
odd = lambda s: hashlib.md5(s.encode()).digest()[0] & 1
rows = dict(a=[], b=[])
T = np.zeros(6, int); off = []; each = []
for f in glob.glob(f'{a.root}/**/*.parquet', recursive=True):
    for b in pq.ParquetFile(f).iter_batches(8, columns=['audio', 'midi', 'kit_name', 'style', 'group_id']):
        for r in b.to_pylist():
            half = {(0, 0): 'a', (1, 1): 'b'}.get((odd(r['kit_name']), odd(r['group_id'])))
            if a.half and half != a.half: continue
            x, sr = sf.read(io.BytesIO(r['audio']['bytes'])); x = x if x.ndim == 1 else x.mean(1); g = gcd(sr, 44100); x = resample_poly(x, 44100 // g, sr // g) if sr != 44100 else x
            m = r['midi']; m = m['bytes'] if isinstance(m, dict) else m; t, ev = 0., []
            for e in mido.MidiFile(file=io.BytesIO(m)):
                t += e.time
                if e.type == 'note_on' and e.velocity > 0 and t < len(x) / 44100: ev.append((t, e.velocity))
            hits = []
            for t, v in ev:
                if hits and t - hits[-1][0] < .015: hits[-1][1] = max(v, hits[-1][1])
                else: hits.append([t, v])
            with tempfile.NamedTemporaryFile() as h:
                x.astype('<f4').tofile(h.name); out = [l.split() for l in subprocess.run([a.cli, h.name] + a.how.split(), capture_output=True, text=True, check=True).stdout.split('\n') if l]; det = [int(l[0]) / 44100 for l in out]
            used, k = set(), 0
            for t, v in hits:
                c = [j for j in range(len(det)) if j not in used and abs(det[j] - t) < .025]; T += [1, 0, 0, v < 30, 0, 0]
                if c: j = min(c, key=lambda j: abs(det[j] - t)); used.add(j); k += 1; T += [0, 1, 0, 0, v < 30, 0]; off.append(1000 * (det[j] - t))
            if half: rows[half] += [[j in used] + list(map(float, out[j][2:])) for j in range(len(det))]
            T += [0, 0, len(det), 0, 0, 0]; each.append((2 * k / max(1, len(hits) + len(det)), r['kit_name'], r['style']))
n, tp, d, q, qt, _ = T; print(f'{len(each)} performances, {n} hits: found {tp / n:.3f} right {tp / d:.3f} F1 {2 * tp / (n + d):.3f}; quiet {qt}/{q}; late by {np.median(off):+.1f} ms, half within {np.percentile(np.abs(np.array(off) - np.median(off)), 50):.1f}')
kits = {}
for s, k, _ in each: kits.setdefault(k, []).append(s)
print('kits:', '; '.join(f'{k} {np.mean(v):.2f}' for k, v in sorted(kits.items(), key=lambda z: np.mean(z[1]))[:12]))
if a.dump:
    for k, v in rows.items(): np.save(f'{a.dump}/egmd_{k}.npy', np.array(v, float))
