"""Ideas for finding more notes without training, each against the detector as it is (evaluate_guitarset.py's takes; tune first, then the ones held back):
votes of the same model on the take retuned and shifted.

  python listen_again.py --data GUITARSET --cli polyphonic_cli --model notenet.onnx --work WORK [--split tune|held] [--corpus HARD]"""
import argparse, collections, json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf
from scipy.signal import resample_poly
import evaluate_guitarset as gs

ap = argparse.ArgumentParser()
for x in ('data', 'cli', 'model', 'work'): ap.add_argument('--' + x, required=True)
ap.add_argument('--split', default='tune'); ap.add_argument('--corpus'); ap.add_argument('--jobs', type=int, default=10); ap.add_argument('--every', type=int, default=1)
ap.add_argument('--only', default='')
a = ap.parse_args()
UP, DOWN = (1000, 1059), (1059, 1000)         # a semitone by reading it faster, slower (within 0.1 cent)


def run(args):
    subprocess.run(list(map(str, args)), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def read_ev(p):
    b = open(p, 'rb').read(); n = np.frombuffer(b, np.int32, 1)[0]; f = np.frombuffer(b, np.float32, offset=4)
    return f[:n].astype(float), f[n:n + 88 * n].reshape(n, 88).astype(float), f[n + 88 * n:n + 176 * n].reshape(n, 88).astype(float)


def write_ev(p, t, note, on):
    with open(p, 'wb') as f:
        np.int32(len(t)).tofile(f); t.astype(np.float32).tofile(f); note.astype(np.float32).tofile(f); on.astype(np.float32).tofile(f)


def evidence(x, sr, tmp, name):
    w, e = Path(tmp, name + '.wav'), Path(tmp, name + '.ev')
    sf.write(w, x, sr, subtype='FLOAT')
    run([a.cli, w, '--detector', 'learned', '--model', a.model, '--notes-only', '--dump-evidence', e])
    return read_ev(e)


def moved(ev, t, ratio, offset, keys):
    """Evidence of the changed take, at the plain take's times and keys."""
    t2, note, on = ev
    at = t / ratio + offset
    out = []
    for m in (note, on):
        y = np.stack([np.interp(at, t2, m[:, k]) for k in range(88)], 1)
        y = np.roll(y, -keys, 1)
        if keys > 0: y[:, -keys:] = 0
        if keys < 0: y[:, :-keys] = 0
        out.append(y)
    return out


VARIANTS = ['plain', 'shifted', 'retuned', 'all four', 'all four, geometric', 'all four, lower bar', 'most sure']


def listen(job):
    wav, name = job
    x, sr = sf.read(wav)
    if x.ndim > 1: x = x.mean(1)
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        sf.write(Path(tmp, 'x.wav'), x, sr, subtype='FLOAT')
        t, n0, o0 = evidence(x, sr, tmp, 'a')
        pad = int(.7 * sr)
        n1, o1 = moved(evidence(np.r_[np.zeros(pad), x], sr, tmp, 'b'), t, 1, pad / sr, 0)
        r = UP[1] / UP[0]
        n2, o2 = moved(evidence(resample_poly(x, *UP), sr, tmp, 'c'), t, r, 0, 1)
        n3, o3 = moved(evidence(resample_poly(x, *DOWN), sr, tmp, 'd'), t, 1 / r, 0, -1)
        N, O = np.stack([n0, n1, n2, n3]), np.stack([o0, o1, o2, o3])
        geo = lambda m: np.exp(np.log(np.clip(m, 1e-4, 1)).mean(0))
        made = {'plain': (n0, o0, []), 'shifted': (N[:2].mean(0), O[:2].mean(0), []), 'retuned': (N[[0, 2, 3]].mean(0), O[[0, 2, 3]].mean(0), []),
                'all four': (N.mean(0), O.mean(0), []), 'all four, geometric': (geo(N), geo(O), []),
                'all four, lower bar': (N.mean(0), O.mean(0), ['--decode', DECODE]), 'most sure': (N.max(0), O.max(0), [])}
        for v, (n, o, more) in made.items():
            if a.only and v not in a.only.split('|') and v != 'plain': continue
            e, j = Path(tmp, 'e.ev'), Path(tmp, 'e.json')
            write_ev(e, t, n, o)
            run([a.cli, Path(tmp, 'x.wav'), '--detector', 'learned', '--evidence', e, '--notes-only', '--json', j] + more)
            d = json.load(open(j)); hop = d['hop'] / d['sampleRate']
            out[v] = [(q['start'] * hop, (q['end'] + 1) * hop, 69 + 12 * np.log2(np.median(q['f0']) / 440)) for q in d['notes'] if q['active'] and q['f0']]
    return name, out


DECODE = '0.40,0.25,0.35'
if __name__ == '__main__':
    jobs, truth = [], {}
    if a.corpus:
        tmpc = tempfile.mkdtemp()
        for f in sorted(Path(a.corpus).glob('*.npz'))[::a.every]:
            m = json.load(open(str(f)[:-4] + '.json')); w = Path(tmpc, f.stem + '.wav'); sf.write(w, np.load(f)['mix'], 44100, subtype='FLOAT')
            truth[f.stem] = ([(n['onset'], n['offset'], n['midi']) for n in m['notes']], m['kind']); jobs.append((w, f.stem))
    else:
        for n in gs.takes(a.data)[::a.every]:
            if (gs.split_of(n) == 'tune') == (a.split == 'tune'):
                truth[n] = (gs.annotations(a.data, n)[0], n.split('_')[-1]); jobs.append((gs.audio(a.data, n, 'mic'), n))
    table = collections.defaultdict(lambda: np.zeros(3))
    with ThreadPoolExecutor(a.jobs) as pool:
        for name, out in pool.map(listen, jobs):
            ref, kind = truth[name]
            for v, est in out.items():
                k = np.array(gs.score_notes(ref, est)); table[v, kind] += k; table[v, 'ALL'] += k
    kinds = sorted({k for _, k in table if k != 'ALL'}) + ['ALL']
    for v in VARIANTS:
        if (v, 'ALL') in table:
            print(f'{v:22s}', '  '.join(f"{k} F1 {200 * table[v, k][0] / (table[v, k][1] + table[v, k][2]):.1f} found {100 * table[v, k][0] / table[v, k][1]:.1f} right {100 * table[v, k][0] / table[v, k][2]:.1f}" for k in (kinds if not a.corpus else ['band', 'ALL'])), flush=True)
