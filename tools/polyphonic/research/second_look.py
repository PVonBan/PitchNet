"""A second look at every note and half-heard candidate once the chords are read: does knowing the chord, the key's own ringing and what else
starts with it tell the real ones better than the detector's own certainty? Learned on tuning players, judged on players left out.
  python second_look.py --data D --cli CLI --model M --work W --tracker ct --decode .75,.3,.55 --corpus HARD"""
import argparse, collections, json, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, mir_eval, soundfile as sf
from sklearn.ensemble import HistGradientBoostingClassifier
import evaluate_guitarset as gs
ap = argparse.ArgumentParser()
for x in ('data', 'cli', 'model', 'work', 'tracker', 'decode', 'corpus'): ap.add_argument('--' + x, required=True)
ap.add_argument('--jobs', type=int, default=10); a = ap.parse_args()
W = Path(a.work, 'look'); W.mkdir(exist_ok=True); tag = Path(a.model).stem + '-' + a.decode.replace(',', '_')
run = lambda c: subprocess.run(list(map(str, c)), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
hz = lambda m: 440 * 2 ** ((np.asarray(m) - 69) / 12)
takes = [(n, gs.audio(a.data, n, 'mic'), np.array(gs.annotations(a.data, n)[0])[:, :3], gs.split_of(n), n.split('_')[-1]) for n in gs.takes(a.data)]
for i, f in enumerate(sorted(Path(a.corpus).glob('*.npz'))):
    m = json.load(open(str(f)[:-4] + '.json')); w = W / (f.stem + '.wav')
    if not w.exists(): sf.write(w, np.load(f)['mix'], 44100, subtype='FLOAT')
    takes.append((f.stem, w, np.array([(n['onset'], n['offset'], n['midi']) for n in m['notes']]), 'mix', 'band' if m['kind'] == 'band' else 'hard'))

def read(t):
    e, j = W / f'{t[0]}-{tag}.ev', W / f'{t[0]}-{tag}.json'
    if not j.exists(): run([a.cli, t[1], '--detector', 'learned', '--model', a.model, '--notes-only', '--dump-evidence', e, '--decode', a.decode, '--json', j])
    d = json.load(open(j)); h = d['hop'] / d['sampleRate']
    n = [(q['start'] * h, (q['end'] + 1) * h, 69 + 12 * np.log2(np.median(q['f0']) / 440), np.sqrt(max(q['energy'], 0) / (q['end'] - q['start'] + 1)) or 1e-6, q['active'], q['p']) for q in d['notes'] if q['f0']]
    n = np.array(n, float).reshape(-1, 6)
    with open(W / f'{t[0]}-{tag}.txt', 'w') as f: f.writelines(f'{x[0]:.5f} {x[1]:.5f} {x[2]:.3f} {x[3]:.6g}\n' for x in n if x[4])
    b = np.fromfile(e, np.float32); k = int(np.fromfile(e, np.int32, 1)[0]); return n, (b[1:1 + k], b[1 + k:1 + 89 * k].reshape(k, 88), b[1 + 89 * k:1 + 177 * k].reshape(k, 88))
with ThreadPoolExecutor(a.jobs) as pool: data = list(pool.map(read, takes))
chords = gs.track(a, [(W / f'{t[0]}-{tag}.txt', -1, 0) for t in takes])

def features(n, ev, ch):
    t, note, on = ev; act = n[:, 4] > 0; S = n[act]; X = []
    for x in n:
        i, j = np.searchsorted(t, [x[0] - .03, x[1]]); j = max(j, i + 1); k = int(np.clip(round(x[2]) - 21, 0, 87)); seg = note[i:j, k]
        o = on[max(0, i - 1):i + 6, k].max(initial=0); others = S[(np.abs(S[:, 0] - x[0]) > 1e-6) | (np.abs(S[:, 2] - x[2]) > .01)]
        ring = others[(others[:, 0] < x[1]) & (others[:, 1] > x[0])]; iv = np.round(x[2] - ring[:, 2])
        before = others[(np.abs(others[:, 2] - x[2]) < .7) & (others[:, 0] < x[0])]; same = np.abs(others[:, 0] - x[0]) < .035
        base = [x[4], x[5], seg.mean(), seg.max(), np.median(seg), o, x[1] - x[0], x[2], x[3], on[max(0, i - 1):i + 6].max(initial=0), note[max(0, i - 4):max(1, i - 1), k].mean()]
        context = [len(ring), same.sum(), x[0] - before[:, 1].max() if len(before) else 9, x[0] - before[:, 0].max() if len(before) else 9, (iv == 12).sum(), (iv == -12).sum(), (iv == 19).sum(), (np.abs(iv) == 1).sum(),
                   max((r[3] for r, v in zip(ring, iv) if v in (12, 19, 24)), default=0) / x[3], np.median(ring[:, 3]) / x[3] if len(ring) else 1, x[2] - ring[:, 2].min() if len(ring) else 0,
                   (np.abs(others[:, 2] - x[2]) < .7).sum() / max(1, len(others)), (np.abs((others[:, 2] - x[2] + 6) % 12 - 6) < .7).sum() / max(1, len(others))]
        c = next((c for s, e, c in ch if s <= x[0] + .06 < e), None); pc = round(x[2]) % 12
        X.append((base, context, [-1, -1] if c is None else [float((pc - c[0]) % 12 in c[2]), (pc - c[0]) % 12]))
    return [np.concatenate(r) for r in X]

D = []
for t, (n, ev), ch in zip(takes, data, chords):
    r = t[2]; y = np.zeros(len(n)); act = n[:, 4] > 0
    used = set()
    for idx in (np.where(act)[0], np.where(~act)[0]):        # the reported ones first, then candidates for what is still missing
        free = np.array([i for i in range(len(r)) if i not in used], int)
        k = mir_eval.transcription.match_notes(r[free][:, :2], hz(r[free][:, 2]), n[idx][:, :2], hz(n[idx][:, 2]), offset_ratio=None) if len(free) and len(idx) else []
        used |= {free[i] for i, _ in k}
        for _, j in k: y[idx[j]] = 1
    D.append((np.array(features(n, ev, ch)), y))
NB, NC = 11, 13
player = lambda t: t[0][:2] if t[3] != 'mix' else 'mix'
def fit(rows, cols):
    X = np.concatenate([D[i][0][:, cols] for i in rows if len(D[i][0])]); y = np.concatenate([D[i][1] for i in rows])
    return HistGradientBoostingClassifier(max_iter=200, learning_rate=.06, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=2, random_state=0).fit(X, y)
def judge(rows, P, bar):
    out = {}
    for i in rows:
        t, n = takes[i], data[i][0]; keep = n[:, 4] > 0 if P is None else P[i] > bar
        s = gs.score_notes([tuple(x) for x in t[2]], [tuple(x[:3]) for x in n[keep]]); out[t[4]] = out.get(t[4], 0) + np.array(s)
    return '  '.join(f'{k} {100 * v[0] / v[1]:.1f}/{100 * v[0] / v[2]:.1f} F1 {200 * v[0] / (v[1] + v[2]):.1f}' for k, v in out.items())
tune = [i for i, t in enumerate(takes) if t[3] == 'tune']; mixT = [i for i, t in enumerate(takes) if t[3] == 'mix'][::3]; mixH = [i for i, t in enumerate(takes) if t[3] == 'mix' and i not in set(mixT)]
held = [i for i, t in enumerate(takes) if t[3] in ('player', 'both')]
print('as it is:      tune', judge(tune, None, 0), '|', judge(mixT, None, 0)); print('   left out', judge(held, None, 0), '|', judge(mixH, None, 0))
for name, cols in (('own evidence', range(NB)), ('and its surroundings', range(NB + NC)), ('and the chord', range(NB + NC + 2))):
    cols = list(cols); P = {}
    for who in ('00', '01', '02', '03'):      # the tuning takes: each player by the others
        m = fit([i for i in tune if player(takes[i]) != who] + mixT[::2], cols)
        for i in tune + mixT[1::2]:
            if player(takes[i]) == who or (player(takes[i]) == 'mix' and who == '00'): P[i] = m.predict_proba(D[i][0][:, cols])[:, 1]
    m = fit(tune + mixT, cols)
    for i in held + mixH: P[i] = m.predict_proba(D[i][0][:, cols])[:, 1] if len(D[i][0]) else np.zeros(0)
    for bar in (.35, .42, .5): print(f'{name}, bar {bar}: tune', judge(tune, P, bar), '|', judge(mixT[1::2], P, bar)); print('   left out', judge(held, P, bar), '|', judge(mixH, P, bar))
