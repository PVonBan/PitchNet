"""A second look at every note and half-heard candidate: a small tree model on the detector's evidence and on what sounds around the note
(PolySecondLook.h). Learned on GuitarSet's tuning takes and the hard corpora; judged on the players left out, and on each instrument by
a model that never heard it. (Tried first with the chord read under the note as well: nothing more.)
  python second_look.py --data D --cli CLI --model M --work W --decode .75,.4,.55 --corpus HARD[,HARD2] [--header PolySecondLookModel.h]
CLI: a polyphonic_cli without the second look (--no-second-look)."""
import argparse, collections, json, re, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, mir_eval, soundfile as sf
from sklearn.ensemble import HistGradientBoostingClassifier
import evaluate_guitarset as gs
ap = argparse.ArgumentParser()
for x in ('data', 'cli', 'model', 'work', 'decode', 'corpus'): ap.add_argument('--' + x, required=True)
ap.add_argument('--jobs', type=int, default=10); ap.add_argument('--header'); ap.add_argument('--bar', type=float, default=.35); ap.add_argument('--cli-args', default=''); ap.add_argument('--sets', help="evaluate_real.py's folder: real ensembles and orchestral notes too"); a = ap.parse_args()
W = Path(a.work, 'look'); W.mkdir(exist_ok=True); tag = Path(a.model).stem + '-' + a.decode.replace(',', '_')
run = lambda c: subprocess.run(list(map(str, c)), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
hz = lambda m: 440 * 2 ** ((np.asarray(m) - 69) / 12)
takes = [(n, gs.audio(a.data, n, 'mic'), np.array(gs.annotations(a.data, n)[0])[:, :3], gs.split_of(n), n.split('_')[-1]) for n in gs.takes(a.data)]
INSTS = {}
for c, f in [(c, f) for c in a.corpus.split(',') for f in sorted(Path(c).glob('*.npz'))]:
    m = json.load(open(str(f)[:-4] + '.json')); name = Path(c).name + '-' + f.stem; w = W / (name + '.wav'); INSTS[name] = set(m['insts'])
    if not w.exists(): sf.write(w, np.load(f)['mix'], 44100, subtype='FLOAT')
    takes.append((name, w, np.array([(n['onset'], n['offset'], n['midi']) for n in m['notes']]), 'mix', 'band' if m['kind'] == 'band' else 'hard'))
TOL = {}
if a.sets:
    import evaluate_real as er
    for t in list(er.urmp(a.sets)) + list(er.tinysol(a.sets, Path(a.work, 'real'))):
        takes.append((t['set'] + '-' + t['name'], t['wav'], t['notes'], 'real held' if t['held'] else 'real', {'urmp': 'solo' if t['group'].startswith('solo') else 'ensemble', 'tinysol': 'notes'}[t['set']]))

def read(t):
    e, j = W / f'{t[0]}-{tag}.ev', W / f'{t[0]}-{tag}.json'
    if not j.exists(): run([a.cli, t[1], '--detector', 'learned', '--model', a.model, '--notes-only', '--dump-evidence', e, '--decode', a.decode, '--json', j] + a.cli_args.split())
    d = json.load(open(j)); h = d['hop'] / d['sampleRate']
    n = [(q['start'] * h, (q['end'] + 1) * h, 69 + 12 * np.log2(np.median(q['f0']) / 440), np.sqrt(max(q['energy'], 0) / (q['end'] - q['start'] + 1)) or 1e-6, q['active'], q['p']) for q in d['notes'] if q['f0']]
    n = np.array(n, float).reshape(-1, 6)
    with open(W / f'{t[0]}-{tag}.txt', 'w') as f: f.writelines(f'{x[0]:.5f} {x[1]:.5f} {x[2]:.3f} {x[3]:.6g}\n' for x in n if x[4])
    b = np.fromfile(e, np.float32); k = int(np.fromfile(e, np.int32, 1)[0]); return n, (b[1:1 + k], b[1 + k:1 + 89 * k].reshape(k, 88), b[1 + 89 * k:1 + 177 * k].reshape(k, 88))
with ThreadPoolExecutor(a.jobs) as pool: data = list(pool.map(read, takes))

NAMES = 'reported,evidence mean,evidence max,onset at its key,length,midi,onset at any key,evidence before,sounding with it,starting with it,since the key ended,since the key started,an octave over one,an octave under one,a twelfth over one,a semitone beside one,level of its possible parent,level of the others,above the lowest'.split(',')

def features(n, ev):
    t, note, on = ev; S = n[n[:, 4] > 0]; X = []
    for x in n:
        i, j = np.searchsorted(t, [x[0] - .03, x[1]]); i = min(i, len(t) - 1); j = max(j, i + 1); k = int(np.clip(np.floor(x[2] + .5) - 21, 0, 87)); seg = note[i:j, k]; lo = max(0, i - 1)
        others = S[~((S[:, 0] == x[0]) & (S[:, 2] == x[2]))]
        ring = others[(others[:, 0] < x[1]) & (others[:, 1] > x[0])]; iv = np.floor(x[2] - ring[:, 2] + .5)
        before = others[(np.abs(others[:, 2] - x[2]) < .7) & (others[:, 0] < x[0])]; pre = note[max(0, i - 4):lo, k]
        X.append([x[4], seg.mean(), seg.max(), on[lo:i + 6, k].max(), x[1] - x[0], x[2], on[lo:i + 6].max(), pre.mean() if len(pre) else 0,
                  len(ring), (np.abs(others[:, 0] - x[0]) < .035).sum(), min(9, x[0] - before[:, 1].max()) if len(before) else 9, min(9, x[0] - before[:, 0].max()) if len(before) else 9,
                  (iv == 12).sum(), (iv == -12).sum(), (iv == 19).sum(), (np.abs(iv) == 1).sum(), max([r[3] for r, v in zip(ring, iv) if v in (12, 19, 24)], default=0) / x[3],
                  np.sort(ring[:, 3])[len(ring) // 2] / x[3] if len(ring) else 1, x[2] - ring[:, 2].min() if len(ring) else 0])
    return np.array(X, float).reshape(-1, len(NAMES))

D = []
for t, (n, ev) in zip(takes, data):
    r = t[2]; y = np.zeros(len(n)); act = n[:, 4] > 0
    used = set()
    for idx in (np.where(act)[0], np.where(~act)[0]):        # the reported ones first, then candidates for what is still missing
        free = np.array([i for i in range(len(r)) if i not in used], int)
        k = mir_eval.transcription.match_notes(r[free][:, :2], hz(r[free][:, 2]), n[idx][:, :2], hz(n[idx][:, 2]), offset_ratio=None) if len(free) and len(idx) else []
        used |= {free[i] for i, _ in k}
        for _, j in k: y[idx[j]] = 1
    D.append((features(n, ev), y))
def fit(rows, leave=()):
    cols = [i for i in range(len(NAMES)) if i not in leave]
    X = np.concatenate([D[i][0] for i in rows])[:, cols]; y = np.concatenate([D[i][1] for i in rows])
    m = HistGradientBoostingClassifier(max_iter=120, learning_rate=.08, max_leaf_nodes=12, min_samples_leaf=60, l2_regularization=2, early_stopping=False, random_state=0).fit(X, y)
    return lambda x: m.predict_proba(x[:, cols])[:, 1] if len(x) else np.zeros(0), m
def judge(rows, P, bar):
    out = {}
    for i in rows:
        t, n = takes[i], data[i][0]; keep = n[:, 4] > 0 if P is None else P[i] > bar
        s = gs.score_notes([tuple(x) for x in t[2]], [tuple(x[:3]) for x in n[keep]]); out[t[4]] = out.get(t[4], 0) + np.array(s)
    return '  '.join(f'{k} {100 * v[0] / v[1]:.1f}/{100 * v[0] / v[2]:.1f} F1 {200 * v[0] / (v[1] + v[2]):.1f}' for k, v in sorted(out.items()))
tune = [i for i, t in enumerate(takes) if t[3] == 'tune']; mix = [i for i, t in enumerate(takes) if t[3] == 'mix']; real = [i for i, t in enumerate(takes) if t[3] == 'real']; rest = [i for i, t in enumerate(takes) if t[3] == 'real held']; held = [i for i, t in enumerate(takes) if t[3] in ('player', 'both')]; song = [i for i, t in enumerate(takes) if t[3] == 'song']
who = lambda i: takes[i][0][:2]; insts = sorted(set().union(*INSTS.values())); groups = [insts[g::6] for g in range(6)]
print('as it is:', judge(tune, None, 0)); print('   players left out', judge(held, None, 0), '; songs left out', judge(song, None, 0)); print('   mixtures', judge(mix, None, 0)); print('   orchestra held back', judge(rest, None, 0))
def study(name, leave=()):
    P, Q = {}, {}
    for w in sorted({who(i) for i in tune}):
        f, _ = fit([i for i in tune if who(i) != w] + mix + real, leave)
        for i in tune: 
            if who(i) == w: P[i] = f(D[i][0])
    f, m = fit(tune + mix + real, leave)
    for i in held + song + rest: P[i] = f(D[i][0])
    for g in groups:                # each mixture by a model that heard none of its group's instruments; the mean over its groups
        f, _ = fit(tune + real + [i for i in mix if not INSTS[takes[i][0]] & set(g)], leave)
        for i in mix:
            if INSTS[takes[i][0]] & set(g): Q.setdefault(i, []).append(f(D[i][0]))
    P.update({i: np.mean(q, 0) for i, q in Q.items()})
    for bar in (.25, .3, .35, .4, .45): print(f'{name}, bar {bar}:', judge(tune, P, bar)); print('   players left out', judge(held, P, bar), '; songs left out', judge(song, P, bar)); print('   instruments unheard', judge(mix, P, bar)); print('   orchestra held back', judge(rest, P, bar))
    return m, P
m, P = study('second look')
for x in insts:
    r = [i for i in mix if INSTS[takes[i][0]] == {x}]
    if r: print('  ', x, judge(r, None, 0), '->', judge(r, P, a.bar))
if a.header:
    nodes, starts = [], []
    for (tree,) in m._predictors:
        b = len(nodes); starts.append(b)
        for q in tree.nodes: nodes.append(f"{{{-1 if q['is_leaf'] else int(q['feature_idx'])}, {0 if q['is_leaf'] else q['num_threshold']:.9g}f, {0 if q['is_leaf'] else b + int(q['left'])}, {0 if q['is_leaf'] else b + int(q['right'])}, {q['value'] if q['is_leaf'] else 0:.9g}f}},")
    lines = [' '.join(nodes[i:i + 4]) for i in range(0, len(nodes), 4)]
    lines = [re.sub(r'(?<![\w.\-])(-?\d+)f', r'\1.0f', x) for x in lines]
    Path(a.header).write_text('// Generated by tools/polyphonic/research/second_look.py --header (GuitarSet 1.1.0, CC BY 4.0: THIRD_PARTY_NOTICES.txt; rendered mixtures).\n// Features: '
        + ', '.join(NAMES) + '\n#pragma once\n#include "PolyPurifierModel.h"\n\nnamespace polyphonic { namespace detail { namespace secondLook {\nusing purifier::TreeNode;\n\n'
        + f'static const float kInit = {float(np.ravel(m._baseline_prediction)[0]):.9f}f;\nstatic const float kRate = 1.0f;\nstatic const int kNumTrees = {len(starts)};\nstatic const int kNumFeatures = {len(NAMES)};\nstatic const int kTreeStart[] = {{'
        + ','.join(map(str, starts)) + '};\nstatic const TreeNode kNodes[] = {\n' + '\n'.join(lines) + '\n};\n\n} } } // namespace\n')
    i = held[0]; np.savetxt(a.header + '.check', np.c_[data[i][0][:, [0, 2]], D[i][0], m.predict_proba(D[i][0])[:, 1]], fmt='%.6g', header=takes[i][0])
