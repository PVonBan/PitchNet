"""GuitarSet's notes with their strokes put right by the recordings of each string (strings_say.py says why): a string struck again inside an annotated note
starts a new one, and a new start of the pitch that rang, where the string was not struck, is no start.
  python true_strokes.py --hex SETS/guitarset_hex --out SETS/guitarset_strokes.json
The detector has no part in this. evaluate_guitarset.py --strokes FILE scores against it, train_notenet.py learns from it when it is there."""
import argparse, glob, io, json
from multiprocessing import Pool
import numpy as np, pyarrow.parquet as pq, soundfile as sf
STRUCK, NOT = 10., 2.          # dB: what agreed strokes pass 61 to 94 % of the time and random places 2 %; and what those stay under 14 % and these 91 %


def one(job):
    from strings_say import jumps
    name, raw, notes = job; y, sr = sf.read(io.BytesIO(raw)); J = jumps(y, sr); out, added, joined = [], 0, 0
    for s in range(6):
        N = sorted([n['onset_s'], n['offset_s'], n['midi']] for n in notes if n['string'] == s); done = []
        for a, b, m in N:
            if done and abs(done[-1][2] - m) < .5 and a - done[-1][1] < .07 and J[s, max(0, int((a - .05) / .005)):int((a + .05) / .005) + 1].max(initial=-99) < NOT: done[-1][1] = b; joined += 1; continue
            done.append([a, b, m]); i, j = int((a + .08) / .005), int((b - .06) / .005); k = i
            while k < j:
                if J[s, k] >= STRUCK and J[s, k] == J[s, max(0, k - 8):k + 9].max(): t = k * .005; done[-1][1] = t; done.append([t, b, m]); added += 1; k += 14
                else: k += 1
        out += done
    return name, sorted(out), added, joined, len(notes)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--hex', required=True); p.add_argument('--out', required=True); a = p.parse_args(); R = {}; T = np.zeros((2, 3), int)
    for f in sorted(glob.glob(a.hex + '/**/*.parquet', recursive=True)):
        rows = [(r['track_id'], r['audio_hex_debleeded']['bytes'], r['notes']) for b in pq.ParquetFile(f).iter_batches(8, columns=['track_id', 'audio_hex_debleeded', 'notes']) for r in b.to_pylist()]
        with Pool(10) as pool:
            for name, notes, *c in pool.imap_unordered(one, rows): R[name] = [[round(float(v), 4) for v in n] for n in notes]; T[int(name.endswith('comp'))] += c
    json.dump(R, open(a.out, 'w')); [print(k, f'{t[2]} notes, {t[0]} strokes put in, {t[1]} taken out') for k, t in zip(('solo', 'comp'), T)]
