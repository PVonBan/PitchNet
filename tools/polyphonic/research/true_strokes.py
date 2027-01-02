"""GuitarSet's notes with their strokes put right by the recordings of each string (strings_say.py says why): a string struck again inside an annotated note
starts a new one. (Taking starts out where the string's level does not jump was tried: most of those are heard by the detector too, through a microphone
and without having seen them, so they are soft strokes, not faults.)
  python true_strokes.py --hex SETS/guitarset_hex --out SETS/guitarset_strokes.json
The detector has no part in this. evaluate_guitarset.py --strokes FILE scores against it, train_notenet.py learns from it when it is there."""
import argparse, glob, io, json
from multiprocessing import Pool
import numpy as np, pyarrow.parquet as pq, soundfile as sf
STRUCK = 10.          # dB: what agreed strokes pass 61 to 94 % of the time and random places 2 %


def one(job):
    from strings_say import jumps
    name, raw, notes = job; y, sr = sf.read(io.BytesIO(raw)); J = jumps(y, sr); out, added = [], 0
    for s in range(6):
        N = sorted([n['onset_s'], n['offset_s'], n['midi']] for n in notes if n['string'] == s); done = []
        for a, b, m in N:
            done.append([a, b, m]); i, j = int((a + .08) / .005), int((b - .06) / .005); k = i
            while k < j:
                if J[s, k] >= STRUCK and J[s, k] == J[s, max(0, k - 8):k + 9].max(): t = k * .005; done[-1][1] = t; done.append([t, b, m]); added += 1; k += 14
                else: k += 1
        out += done
    return name, sorted(out), added, len(notes)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--hex', required=True); p.add_argument('--out', required=True); a = p.parse_args(); R = {}; T = np.zeros((2, 2), int)
    for f in sorted(glob.glob(a.hex + '/**/*.parquet', recursive=True)):
        rows = [(r['track_id'], r['audio_hex_debleeded']['bytes'], r['notes']) for b in pq.ParquetFile(f).iter_batches(8, columns=['track_id', 'audio_hex_debleeded', 'notes']) for r in b.to_pylist()]
        with Pool(10) as pool:
            for name, notes, *c in pool.imap_unordered(one, rows): R[name] = [[round(float(v), 4) for v in n] for n in notes]; T[int(name.endswith('comp'))] += c
    json.dump(R, open(a.out, 'w')); [print(k, f'{t[1]} notes, {t[0]} strokes put in') for k, t in zip(('solo', 'comp'), T)]
