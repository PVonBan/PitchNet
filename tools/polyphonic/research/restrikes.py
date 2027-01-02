"""Strokes on a note that already rings: which of them are real. Half of what is still wrong with strummed chords (note_errors.py) is a stroke missed or
added there. For each place where a note that sounds may have been struck again - one the detector reported, and one it heard but did not think enough of -
what the recording itself says is weighed beside the network's evidence: how much the note's own partials rise, and whether the others that ring do too.
  python restrikes.py --data D --work W --cli CLI --model M --corpus HARD[,HARD2] [--header PolyRestrikeModel.h]
CLI: polyphonic_cli as it is (with the second look). Judged on the players left out, and on each instrument by a model that never heard it."""
import argparse, json, pickle, subprocess
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import numpy as np, mir_eval, soundfile as sf
from sklearn.ensemble import HistGradientBoostingClassifier
import evaluate_guitarset as gs

NAMES = ['cut', 'onset at its key', 'onset at any key', 'evidence before', 'evidence after', 'lowest evidence', 'its partials rise', 'most rise', 'share rising', 'all rises', 'treble rises',
         'others rise', 'sounding with it', 'starting with it', 'onsets of the others', 'since it started', 'till it ends', 'midi', 'level', 'rise later']
hz = lambda m: 440 * 2 ** ((np.asarray(m) - 69) / 12)
WEIGHT = dict(tune=1, mix=1)
LOW = .06                  # an onset the network gives at least this is a place to look at
NEAR = .07                 # a note of the key this soon after the last one: a stroke into what rings


def spectrum(x, sr, t):
    """Magnitudes 30 ms before and after t (46 ms windows) and after that."""
    n = int(round(2048 * sr / 44100)); w = np.hanning(n); out = []
    for d in (-.028, .028, .060):
        a = int(round((t + d) * sr)) - n // 2
        s = np.zeros(n); lo, hi = max(0, a), min(len(x), a + n)
        if hi > lo: s[lo - a:hi - a] = x[lo:hi]
        out.append(np.abs(np.fft.rfft(s * w, 2 * n)))
    return out, sr / (2 * n)


def rises(spec, bin_hz, midi):
    """dB each partial grows over t: (weighted mean, largest, share over 1 dB, the same mean later)."""
    f = hz(midi) * np.arange(1, 13); f = f[f < 7000]
    amp = lambda s: np.array([s[max(0, int(k / bin_hz) - 1):int(k / bin_hz) + 3].max() for k in f])
    b, a, c = (amp(s) for s in spec)
    floor = 1e-3 * max(b.max(), a.max()) + 1e-9
    d, e = 20 * np.log10((a + floor) / (b + floor)), 20 * np.log10((c + floor) / (b + floor))
    w = np.sqrt(np.maximum(a, b)); w /= w.sum()
    return (d * w).sum(), np.sort(d)[-2:].mean(), ((d > 1) * w).sum(), (e * w).sum()


def places(job):
    """(notes, candidates, features, labels): a candidate is (note index, time, already cut there?)."""
    name, wav, ref, notes, ev = job
    x, sr = sf.read(wav); x = x if x.ndim == 1 else x.mean(1)
    t, note, on = ev; step = t[1] - t[0]; C, X = [], []
    def look(i, s, cut, prev):
        n = notes[i]; k = int(np.clip(round(n[2]) - 21, 0, 87)); f = int(np.clip(np.searchsorted(t, s), 0, len(t) - 1)); lo, hi = max(0, f - 2), min(len(t), f + 4)
        spec, b = spectrum(x, sr, s + .005); r = rises(spec, b, n[2])
        ring = [m for j, m in enumerate(notes) if j != i and j != prev and m[0] < s - .04 and m[1] > s + .03]
        other = [rises(spec, b, m[2])[0] for m in ring]
        start = notes[prev][0] if cut else n[0]
        db = lambda a, c: 10 * np.log10(((a + 1e-9) ** 2).sum() / ((c + 1e-9) ** 2).sum()); tr = int(3000 / b)
        C.append((i, s, cut, prev))
        X.append([cut, on[lo:hi, k].max(), on[lo:hi].max(), note[max(0, f - 6):max(1, f - 1), k].mean(), note[f + 1:f + 7, k].mean() if f + 1 < len(t) else 0, note[max(0, f - 3):f + 3, k].min(),
                  *r[:3], db(spec[1], spec[0]), db(spec[1][tr:], spec[0][tr:]), np.median(other) if other else 0, len(ring), sum(abs(m[0] - s) < .035 and j not in (i, prev) for j, m in enumerate(notes)),
                  np.sort(np.delete(on[lo:hi].max(0), k))[-3:].mean(), min(9, s - start), min(9, n[1] - s), n[2], n[3], r[3]])
    for i, n in enumerate(notes):
        before = [j for j, m in enumerate(notes) if j != i and abs(m[2] - n[2]) < .7 and m[0] < n[0] and -.02 < n[0] - m[1] < NEAR]
        if before: look(i, n[0], 1, before[-1])
        k = int(np.clip(round(n[2]) - 21, 0, 87)); a, b = np.searchsorted(t, [n[0] + .07, n[1] - .05])
        for f in range(max(a, 3), min(b, len(t) - 3)):
            if on[f, k] >= LOW and on[f, k] == on[f - 3:f + 4, k].max() and (not C or C[-1][0] != i or t[f] - C[-1][1] >= .06): look(i, t[f], 0, i)
    return C, np.array(X, float).reshape(-1, len(NAMES))


def labels(ref, notes, C):
    """Is there a played start of that pitch within 50 ms, not one that another reported note accounts for?"""
    y = np.zeros(len(C)); cut = {c[0]: q for q, c in enumerate(C) if c[2]}
    sure = [i for i in range(len(notes)) if i not in cut]; R = list(range(len(ref)))
    for group in ([(None, notes[i][0], notes[i][2]) for i in sure], [(q, c[1], notes[c[0]][2]) for q, c in enumerate(C)]):
        if not R or not group: continue
        s = np.array([g[1] for g in group]); e = np.c_[s, s + .1]; r = ref[R]
        got = mir_eval.transcription.match_notes(r[:, :2], hz(r[:, 2]), e, hz([g[2] for g in group]), offset_ratio=None)
        for _, j in got:
            if group[j][0] is not None: y[group[j][0]] = 1
        used = {R[i] for i, _ in got}; R = [i for i in R if i not in used]
    return y


def rebuilt(notes, C, keep):
    """The notes with each place decided: a stroke taken back joins what rang before it, one put in cuts."""
    out = {i: list(n) for i, n in enumerate(notes)}; into = {}; more = []
    for (i, s, cut, prev), k in sorted(zip(C, keep), key=lambda q: q[0][1]):
        if cut and not k:
            p = prev
            while p in into: p = into[p]
            out[p][1] = max(out[p][1], out[i][1]); into[i] = p; del out[i]
        elif not cut and k: more.append([s, notes[i][1], notes[i][2], notes[i][3]])
    return [tuple(n) for n in out.values()] + [tuple(n) for n in more]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    for v in ('data', 'cli', 'model', 'work', 'corpus'): ap.add_argument('--' + v, required=True)
    ap.add_argument('--jobs', type=int, default=20); ap.add_argument('--again', action='store_true', help='the places and what is heard there, anew'); ap.add_argument('--why', action='store_true'); ap.add_argument('--header'); a = ap.parse_args()
    W = Path(a.work, 'restrikes'); W.mkdir(exist_ok=True); L = Path(a.work, 'look')
    takes = [(n, gs.audio(a.data, n, 'mic'), np.array(gs.annotations(a.data, n)[0])[:, :3], gs.split_of(n), n.split('_')[-1]) for n in gs.takes(a.data)]; INSTS = {}
    for f in [f for c in a.corpus.split(',') for f in sorted(Path(c).glob('*.npz'))]:
        m = json.load(open(str(f)[:-4] + '.json')); name = f.parent.name + '-' + f.stem; w = L / (name + '.wav'); INSTS[name] = set(m['insts'])
        if not w.exists(): sf.write(w, np.load(f)['mix'], 44100, subtype='FLOAT')
        takes.append((name, w, np.array([(n['onset'], n['offset'], n['midi']) for n in m['notes']]), 'mix', 'band' if m['kind'] == 'band' else 'hard'))

    def read(t):
        e, j = W / (t[0] + '.ev'), W / (t[0] + '.json')
        if not j.exists():
            subprocess.run(list(map(str, [a.cli, t[1], '--detector', 'learned', '--model', a.model, '--notes-only', '--dump-evidence', e, '--json', j])), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        d = json.load(open(j)); h = d['hop'] / d['sampleRate']
        n = sorted((q['start'] * h, (q['end'] + 1) * h, 69 + 12 * np.log2(np.median(q['f0']) / 440), np.sqrt(max(q['energy'], 0) / (q['end'] - q['start'] + 1)) or 1e-6) for q in d['notes'] if q['f0'] and q['active'])
        b = np.fromfile(e, np.float32); k = int(np.fromfile(e, np.int32, 1)[0]); return n, (b[1:1 + k], b[1 + k:1 + 89 * k].reshape(k, 88), b[1 + 89 * k:1 + 177 * k].reshape(k, 88))
    with ThreadPoolExecutor(a.jobs) as pool: data = list(pool.map(read, takes))
    kept = W / 'places.pkl'
    if kept.exists() and not a.again: D = pickle.load(open(kept, 'rb'))
    else:
        with ProcessPoolExecutor(a.jobs) as pool: D = list(pool.map(places, [(t[0], t[1], t[2], *d) for t, d in zip(takes, data)], chunksize=4))
        pickle.dump(D, open(kept, 'wb'))
    Y = [labels(t[2], d[0], c) for t, d, (c, _) in zip(takes, data, D)]
    tune = [i for i, t in enumerate(takes) if t[3] == 'tune']; mix = [i for i, t in enumerate(takes) if t[3] == 'mix']; held = [i for i, t in enumerate(takes) if t[3] not in ('tune', 'mix')]
    for what, rows in (('tune', tune), ('mix', mix)):
        c = np.concatenate([D[i][1][:, 0] for i in rows]); y = np.concatenate([Y[i] for i in rows])
        print(what, 'cuts reported', int(c.sum()), 'of them right', int(y[c == 1].sum()), '; other places', int((c == 0).sum()), 'of them strokes', int(y[c == 0].sum()))

    def fit(rows, leave=()):
        cols = [i for i in range(len(NAMES)) if i not in leave]
        X = np.concatenate([D[i][1] for i in rows])[:, cols]; y = np.concatenate([Y[i] for i in rows])
        m = HistGradientBoostingClassifier(max_iter=100, learning_rate=.08, max_leaf_nodes=10, min_samples_leaf=60, l2_regularization=2, early_stopping=False, random_state=0).fit(X, y, sample_weight=np.concatenate([np.full(len(Y[i]), WEIGHT[takes[i][3]]) for i in rows]))
        return (lambda x: m.predict_proba(x[:, cols])[:, 1] if len(x) else np.zeros(0)), m

    def judge(rows, P, bar):
        out = {}
        for i in rows:
            n = data[i][0] if P is None else rebuilt(data[i][0], D[i][0], P[i] > bar)
            out[takes[i][4]] = out.get(takes[i][4], 0) + np.array(gs.score_notes([tuple(x) for x in takes[i][2]], [x[:3] for x in n]))
        return '  '.join(f'{k} {100 * v[0] / v[1]:.1f}/{100 * v[0] / v[2]:.1f} F1 {200 * v[0] / (v[1] + v[2]):.1f}' for k, v in sorted(out.items()))
    insts = sorted(set().union(*INSTS.values())); groups = [insts[g::6] for g in range(6)]; who = lambda i: takes[i][0][:2]
    for what, rows in (('tune', tune), ('held back', held), ('mixtures', mix)):
        print(f'{what}: as it is', judge(rows, None, 0), '| every place right', judge(rows, Y, .5))

    def study(name, leave=(), show=True):
        P, Q = {}, {}
        for w in sorted({who(i) for i in tune}):
            f, _ = fit([i for i in tune if who(i) != w] + mix, leave); P.update({i: f(D[i][1]) for i in tune if who(i) == w})
        f, m = fit(tune + mix, leave); P.update({i: f(D[i][1]) for i in held})
        for g in groups:
            f, _ = fit(tune + [i for i in mix if not INSTS[takes[i][0]] & set(g)], leave)
            for i in mix:
                if INSTS[takes[i][0]] & set(g): Q.setdefault(i, []).append(f(D[i][1]))
        P.update({i: np.mean(q, 0) for i, q in Q.items()})
        for bar in (.2, .25, .3, .35, .4, .45): print(f'{name}, bar {bar}: tune', judge(tune, P, bar), '| unheard', judge(mix, P, bar), *(('| held', judge(held, P, bar)) if show else ()), flush=True)
        return m, P
    if a.why:
        # the strokes reported that nobody annotated: what was annotated around them?
        import collections
        P = {}
        for w in sorted({who(i) for i in tune}):
            f, _ = fit([i for i in tune if who(i) != w] + mix); P.update({i: f(D[i][1]) for i in tune if who(i) == w})
        for what, want in (('false strokes', 0), ('right strokes', 1)):
            n, rows = collections.Counter(), []
            for i in tune:
                if takes[i][4] != 'comp': continue
                r = takes[i][2]
                for (q, s, cut, prev), x, y, p in zip(D[i][0], D[i][1], Y[i], P[i]):
                    if not cut or y != want: continue
                    m = data[i][0][q][2]; near = r[np.abs(r[:, 0] - s) < .05]; same = r[np.abs(r[:, 2] - m) < .6]
                    n['all'] += 1
                    n['chance over .9'] += p > .9; n['chance over .7'] += p > .7
                    n['two or more others annotated as struck then'] += len(near) >= 2
                    over = same[(same[:, 0] < s) & (same[:, 1] > s + .03)]; n['its note annotated as sounding on'] += len(over) > 0
                    n['nothing of that pitch annotated there'] += not len(same[(same[:, 0] < s + .1) & (same[:, 1] > s - .1)])
                    d = np.abs(same[:, 0] - s).min() if len(same) else 9
                    n['a start of that pitch 50 to 150 ms away'] += .05 < d < .15
                    n['a start of that pitch within 50 ms, taken by another note'] += d <= .05
                    n['rises over 3 dB'] += x[6] > 3; n['under 1 dB'] += x[6] < 1
                    n['two or more others struck then and rises over 3 dB'] += len(near) >= 2 and x[6] > 3
                    n['a neighbour a semitone off annotated as struck then'] += any(abs(abs(v - m) - 1) < .4 for v in near[:, 2])
                    rows.append((x[1], x[6], x[15]))
            print(what, n['all']); [print(f'   {100 * v / n["all"]:5.1f} %  {k}') for k, v in n.items() if k != 'all']; print('   medians: onset, rise, seconds since it started', np.round(np.median(rows, 0), 2))
        raise SystemExit
    for w in (1, 3):
        WEIGHT['mix'] = w; study(f'mixtures counted {w} times')
    WEIGHT['mix'] = 3
    for i in range(len(D)):                      # only strokes taken back, none put in
        keep = [q for q, c in enumerate(D[i][0]) if c[2]]; D[i] = ([D[i][0][q] for q in keep], D[i][1][keep]); Y[i] = Y[i][keep]
    study('only taken back')
