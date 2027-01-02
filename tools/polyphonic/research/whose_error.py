"""Notes the detector and GuitarSet's annotation disagree about: what the recording says. At the start each of them gives, how much do the note's own partials
rise (restrikes.py)? For scale: the same where both agree, and at random places inside annotated notes.   python whose_error.py --data D --work W"""
import argparse, collections, json
from multiprocessing import Pool
from pathlib import Path
import numpy as np, mir_eval, soundfile as sf
import evaluate_guitarset as gs, restrikes as rs
p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--work', required=True); a = p.parse_args()
hz = rs.hz


def one(name):
    x, sr = sf.read(gs.audio(a.data, name, 'mic')); x = x if x.ndim == 1 else x.mean(1); rng = np.random.default_rng(1)
    r = np.array(gs.annotations(a.data, name)[0])[:, :3]; d = json.load(open(Path(a.work, 'restrikes', name + '.json'))); h = d['hop'] / d['sampleRate']
    e = np.array(sorted((q['start'] * h, (q['end'] + 1) * h, 69 + 12 * np.log2(np.median(q['f0']) / 440)) for q in d['notes'] if q['f0'] and q['active']))
    def rise(t, m): s, b = rs.spectrum(x, sr, t + .005); return rs.rises(s, b, m)[0]
    k = mir_eval.transcription.match_notes(r[:, :2], hz(r[:, 2]), e[:, :2], hz(e[:, 2]), offset_ratio=None); R, E = {i for i, _ in k}, {j for _, j in k}; out = []
    ringing = lambda q, N, i: any(j != i and abs(n[2] - q[2]) < .7 and n[0] < q[0] and n[1] > q[0] - .07 for j, n in enumerate(N))
    for i, j in k: out.append(('agreed, ringing' if ringing(e[j], e, j) else 'agreed, new', rise(r[i, 0], r[i, 2]), rise(e[j, 0], e[j, 2]), e[j, 0] - r[i, 0]))
    for q in r:
        if q[1] - q[0] > .4: out.append(('random, inside a note', rise(rng.uniform(q[0] + .15, q[1] - .1), q[2]), 0, 0))
    gone = set()
    for i in set(range(len(r))) - R:
        late = [j for j in range(len(e)) if j not in E and j not in gone and abs(e[j, 2] - r[i, 2]) < .7 and abs(e[j, 0] - r[i, 0]) < .15]
        if late:
            j = min(late, key=lambda j: abs(e[j, 0] - r[i, 0])); gone.add(j)
            out.append(('same note, starts 50 to 150 ms apart', rise(r[i, 0], r[i, 2]), rise(e[j, 0], e[j, 2]), e[j, 0] - r[i, 0]))
        else: out.append(('annotated only, ringing' if ringing(r[i], e, -1) else 'annotated only, new', rise(r[i, 0], r[i, 2]), 0, r[i, 1] - r[i, 0]))
    for j in set(range(len(e))) - E - gone: out.append(('reported only, ringing' if ringing(e[j], e, j) else 'reported only, new', 0, rise(e[j, 0], e[j, 2]), e[j, 1] - e[j, 0]))
    return out


if __name__ == '__main__':
    for kind in ('comp', 'solo'):
        with Pool(20) as pool: rows = sum(pool.map(one, [n for n in gs.takes(a.data, kind) if gs.split_of(n) == 'tune']), [])
        print(kind)
        for g in sorted({r[0] for r in rows}):
            v = np.array([r[1:] for r in rows if r[0] == g]); q = lambda c: ' '.join(f'{x:5.1f}' for x in np.percentile(v[:, c], [10, 25, 50, 75, 90])) + f' | over 3 dB {100 * (v[:, c] > 3).mean():3.0f} %'
            print(f'  {g:38s} {len(v):6d}', 'annotated start:', q(0) if v[:, 0].any() else '-', '; reported start:', q(1) if v[:, 1].any() else '-')
            if 'apart' in g: print('      reported later', f'{100 * (v[:, 2] > 0).mean():.0f} %, rise larger at the annotated start {100 * (v[:, 0] > v[:, 1] + 1).mean():.0f} %, at the reported {100 * (v[:, 1] > v[:, 0] + 1).mean():.0f} %')
