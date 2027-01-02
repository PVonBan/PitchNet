"""Who is right about a guitar's strokes, the detector or GuitarSet's notes? Its recordings of each string by itself say (hexaphonic pickup, bleed taken out).
  python strings_say.py --hex SETS/guitarset_hex --data GUITARSET --work WORK [--split tune]
A stroke of a string: its level jumps (1 to 5 kHz and as a whole) within 50 ms of the place. For scale, the same is asked where both agree, and at random places in
annotated notes. A note the detector alone reports is looked for on every string that could play it."""
import argparse, collections, glob, io, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np, mir_eval, pyarrow.parquet as pq, soundfile as sf
from scipy.signal import butter, sosfiltfilt
import evaluate_guitarset as gs
a = None
OPEN = [40, 45, 50, 55, 59, 64]; hz = lambda m: 440 * 2 ** ((np.asarray(m) - 69) / 12)


def jumps(y, sr):
    """For each string the rise (dB) over what sounded before, every 5 ms: the larger of the whole and of its brightness."""
    hop = int(.005 * sr); out = []
    for c in range(y.shape[1]):
        r = []
        for band in (None, (1000, 5000)):
            x = y[:, c] if band is None else sosfiltfilt(butter(4, band, 'band', fs=sr, output='sos'), y[:, c]); e = (x[:len(x) // hop * hop].reshape(-1, hop) ** 2).mean(1); k = np.cumsum(np.r_[0, e]); n = len(e)
            m = lambda i, j: (k[np.clip(j, 0, n)] - k[np.clip(i, 0, n)]) / np.maximum(1, np.clip(j, 0, n) - np.clip(i, 0, n)); t = np.arange(n); floor = np.percentile(e, 95) * 1e-4 + 1e-12
            r.append(10 * np.log10((m(t, t + 4) + floor) / (np.maximum(m(t - 6, t), m(t - 2, t)) + floor)))
        out.append(np.maximum(*r))
    return np.array(out)


def one(job):
    name, raw, notes = job; y, sr = sf.read(io.BytesIO(raw)); J = jumps(y, sr); r = np.array([(n['onset_s'], n['offset_s'], n['midi'], n['string']) for n in notes]); rng = np.random.default_rng(0)
    j = Path(a.work, 'restrikes', name + '.json'); d = json.load(open(j)); h = d['hop'] / d['sampleRate']
    e = np.array(sorted((q['start'] * h, (q['end'] + 1) * h, 69 + 12 * np.log2(np.median(q['f0']) / 440)) for q in d['notes'] if q['f0'] and q['active']))
    top = lambda s, t, w=.05: J[int(s), max(0, int((t - w) / .005)):int((t + w) / .005) + 1].max(initial=-99)
    k = mir_eval.transcription.match_notes(r[:, :2], hz(r[:, 2]), e[:, :2], hz(e[:, 2]), offset_ratio=None); R, E = {i for i, _ in k}, {q for _, q in k}; out = []
    ring = lambda q, N, i: any(o != i and abs(n[2] - q[2]) < .7 and n[0] < q[0] and n[1] > q[0] - .07 for o, n in enumerate(N))
    for i, q in k: out.append(('agreed, ringing' if ring(e[q], e, q) else 'agreed, new', top(r[i, 3], r[i, 0])))
    for q in r:
        if q[1] - q[0] > .5: out.append(('random place in a note', top(q[3], rng.uniform(q[0] + .15, q[1] - .1))))
    for i in set(range(len(r))) - R: out.append(('annotated only, ' + ('ringing' if ring(r[i], e, -1) else 'new'), top(r[i, 3], r[i, 0])))
    for q in set(range(len(e))) - E:
        t, m = e[q, 0], e[q, 2]; on = [n[3] for n in r if abs(n[2] - m) < .7 and n[0] - .1 < t < n[1] + .1]      # the string that plays it there, by the annotation
        can = on or [s for s in range(6) if -.7 <= m - OPEN[s] <= 20 and not any(n[3] == s and n[0] - .05 < t < n[1] - .05 and abs(n[2] - m) > .7 for n in r)]
        out.append((('reported only, ringing' if ring(e[q], e, q) else 'reported only, new') + ('' if on else ', nothing annotated there'), max([top(s, t) for s in can], default=-99)))
    return name, out


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--hex', required=True); p.add_argument('--data', required=True); p.add_argument('--work', required=True); p.add_argument('--split', default='tune'); a = p.parse_args()
    S = collections.defaultdict(list)
    for f in sorted(glob.glob(a.hex + '/**/*.parquet', recursive=True)):
        rows = [(r['track_id'], r['audio_hex_debleeded']['bytes'], r['notes']) for b in pq.ParquetFile(f).iter_batches(8, columns=['track_id', 'audio_hex_debleeded', 'notes']) for r in b.to_pylist() if gs.split_of(r['track_id']) == a.split and r['track_id'].endswith('comp')]
        with Pool(20, initializer=globals().__setitem__, initargs=('a', a)) as pool:
            for _, o in pool.imap_unordered(one, rows):
                for g, v in o: S[g].append(v)
    for g, v in sorted(S.items()): v = np.array(v); print(f'{g:52s} {len(v):6d}  rises dB (10, 25, 50, 75, 90 %)', ' '.join(f'{x:5.1f}' for x in np.percentile(v, [10, 25, 50, 75, 90])), ' over 3 / 6 / 10 dB:', ' '.join(f'{100 * (v > x).mean():4.0f}' for x in (3, 6, 10)))
