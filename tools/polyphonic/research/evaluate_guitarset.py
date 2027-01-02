"""Chords and notes on real guitar playing: GuitarSet (Xi et al., ISMIR 2018; CC BY 4.0, https://zenodo.org/records/3371780), 6 players, 360 takes of
about 30 s, recorded with a microphone and with a pickup on each string, every note and chord annotated.

  python evaluate_guitarset.py detect --data GUITARSET --cli polyphonic_cli --model notenet.onnx --work WORK [--audio mic|pickup] [--detector learned]
  python evaluate_guitarset.py score  --data GUITARSET --work WORK --tracker chord_track [--audio mic|pickup] [--tag NAME] [--compare NAME] [--show]

GUITARSET holds annotation/, audio_mono-mic/ and audio_mono-pickup_mix/, unzipped. `detect` keeps each take's notes in WORK; `score` reads the chords from them
(chord_track.cpp) and, to tell the naming from the hearing, from the true notes as well. Needs numpy and mir_eval.

Never tuned on: players 04 and 05, and progression 3 of every style (all players play the same 15 progressions, so a new player alone is not a new song).
tune = players 00-03, progressions 1 and 2; song = the same players, progression 3; player = players 04, 05, progressions 1 and 2; both = 04, 05, progression 3.

Chords are scored on the accompaniment takes ("comp"), against the chords PERFORMED (the sheet's are in the files too), by the time they last:
  root   the root. Two names for the same notes (C6 = Am7, Csus2 = Gsus4, dim7) are both right, here and below.
  triad  root and major / minor, where the chord has a third
  full   every tone of the chord and no other; a fifth may be missing or added in either
  exact  full, and under the annotated root (C6 over a C is not Am7)
  bass   the lowest note's name
  change chord changes found within 0.25 s (F1), P and R
Notes: mir_eval, onset within 50 ms, pitch within 50 cents, ends not judged."""
import argparse, collections, json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

PC = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)
DEGREE = {1: 0, 2: 2, 3: 4, 4: 5, 5: 7, 6: 9, 7: 11}
SHORT = {'': [0, 4, 7], 'maj': [0, 4, 7], 'min': [0, 3, 7], 'dim': [0, 3, 6], 'aug': [0, 4, 8], 'maj7': [0, 4, 7, 11], 'min7': [0, 3, 7, 10], '7': [0, 4, 7, 10],
         'dim7': [0, 3, 6, 9], 'hdim7': [0, 3, 6, 10], 'minmaj7': [0, 3, 7, 11], 'maj6': [0, 4, 7, 9], 'min6': [0, 3, 7, 9], '9': [0, 4, 7, 10, 2],
         'maj9': [0, 4, 7, 11, 2], 'min9': [0, 3, 7, 10, 2], 'sus4': [0, 5, 7], 'sus2': [0, 2, 7], '5': [0, 7], '1': [0], '11': [0, 4, 7, 10, 2, 5],
         'min11': [0, 3, 7, 10, 2, 5], 'maj11': [0, 4, 7, 11, 2, 5], '13': [0, 4, 7, 10, 2, 9], 'min13': [0, 3, 7, 10, 2, 9], 'maj13': [0, 4, 7, 11, 2, 9]}


def accidental(s):
    return s.count('#') - s.count('b')


def degree(s):
    m = re.fullmatch(r'([#b]*)(\d+)', s.strip())
    n = int(m[2])
    return (DEGREE[(n - 1) % 7 + 1] + accidental(m[1])) % 12


def parse(label):
    """A Harte label: (root, bass, set of intervals), or None for no chord."""
    if label in ('N', 'X', ''):
        return None
    m = re.fullmatch(r'([A-G])([#b]*)(?::([^(/]*))?(?:\(([^)]*)\))?(?:/(.*))?', label)
    if not m:
        raise ValueError('cannot read chord ' + label)
    root = (PC[m[1]] + accidental(m[2])) % 12
    tones = set(SHORT[m[3] or '']) if (m[3] or not m[4]) else {0}
    for t in (m[4] or '').split(','):
        t = t.strip()
        if t:
            tones = tones - {degree(t[1:])} if t[0] == '*' else tones | {degree(t)}
    bass = degree(m[5]) if m[5] else 0
    return root, (root + bass) % 12, frozenset(tones | {bass})


def split_of(name):
    """tune, song, player or both (see above)."""
    player, song = name[:2], re.match(r'\d\d_[A-Za-z]+(\d)', name)[1]
    return [['tune', 'song'], ['player', 'both']][player in ('04', '05')][song == '3']


STROKES = {}          # true_strokes.py's notes, where they are asked for


def annotations(data, name):
    d = json.load(open(next(Path(data, 'annotation').rglob(name + '.jams'))))
    notes, chords, beats = [], [], []
    late = {'04_BN3-154-E_comp': .409, '04_Jazz1-200-B_comp': .309}.get(name, 0.)        # known faults of the set (github.com/marl/guitarset/issues/5)
    for a in d['annotations']:
        rows = a['data']
        if a['namespace'] == 'note_midi':
            notes += [(r['time'] - late, r['time'] - late + r['duration'], r['value']) for r in rows]
        elif a['namespace'] == 'chord':
            chords.append([(r['time'], r['time'] + r['duration'], r['value']) for r in rows])
        elif a['namespace'] == 'beat_position':
            beats = [(r['time'], r['value']['position'], r['value']['num_beats']) for r in rows]
    if STROKES: notes = [tuple(n) for n in STROKES[name]]
    return sorted(notes), chords, beats


def grid(beats):
    """The beat's length and a downbeat, straight through the annotated ones (the players had a click)."""
    t = np.array([b[0] for b in beats])
    step, origin = np.polyfit(np.arange(len(t)), t, 1)
    first = next(i for i, b in enumerate(beats) if b[1] == 1)
    return step, origin + first * step


def takes(data, kind=''):
    return sorted(p.stem for p in Path(data, 'annotation').rglob('*.jams') if p.stem.endswith(kind))


def audio(data, name, which):
    folder, tail = ('audio_mono-mic', '_mic') if which == 'mic' else ('audio_mono-pickup_mix', '_mix')
    return next(Path(data, folder).rglob(name + tail + '.wav'))


def detect(a):
    out = Path(a.work, 'notes-' + a.audio + a.suffix)
    out.mkdir(parents=True, exist_ok=True)

    def one(name):
        if (out / (name + '.txt')).exists():
            return
        j = out / (name + '.json')
        subprocess.run([a.cli, str(audio(a.data, name, a.audio)), '--detector', a.detector, '--model', a.model, '--notes-only', '--json', str(j)] + a.cli_args.split(),
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        d = json.load(open(j))
        hop = d['hop'] / d['sampleRate']
        with open(out / (name + '.tmp'), 'w') as f:
            for n in d['notes']:
                if n['active'] and n['f0']:
                    midi = 69 + 12 * np.log2(np.median(n['f0']) / 440)
                    frames = n['end'] - n['start'] + 1
                    f.write(f"{n['start'] * hop:.5f} {(n['start'] + frames) * hop:.5f} {midi:.3f} {np.sqrt(max(n['energy'], 0) / frames) or 1e-6:.6g}\n")
        j.unlink()
        (out / (name + '.tmp')).rename(out / (name + '.txt'))
    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(one, takes(a.data)))
    print(len(list(out.glob('*.txt'))), 'takes in', out)


def same(ref, est):
    """(root, triad or None, full, bass) right?"""
    if ref is None or est is None:
        both = ref is None and est is None
        return both, None, both, both
    up = lambda c: frozenset((c[0] + i) % 12 for i in c[2])
    fifth = lambda c: (c[0] + 7) % 12
    full = (up(ref) | {fifth(ref)} if ref[0] == est[0] else up(ref)) == (up(est) | {fifth(est)} if ref[0] == est[0] else up(est))
    root = ref[0] == est[0] or full
    third = lambda c: 'maj' if 4 in c[2] else 'min' if 3 in c[2] else None
    triad = None if third(ref) is None else full or (ref[0] == est[0] and third(ref) == third(est))
    return root, triad, full, ref[1] == est[1]


def merged(spans):
    out = []
    for s in spans:
        if out and out[-1][2] == s[2] and s[0] - out[-1][1] < .05:
            out[-1] = (out[-1][0], s[1], s[2])
        else:
            out.append(tuple(s))
    return out


def score_chords(ref, est):
    """ref, est: (start, end, chord) lists. Seconds right per measure, and the changes."""
    got = collections.Counter()
    edges = sorted({t for s in ref + est for t in s[:2]})
    lo, hi = ref[0][0], ref[-1][1]
    at = lambda spans, t: next((s[2] for s in spans if s[0] <= t < s[1]), None)
    for x, y in zip(edges, edges[1:]):
        x, y = max(x, lo), min(y, hi)
        if y <= x:
            continue
        r, e = at(ref, (x + y) / 2), at(est, (x + y) / 2)
        if r is None:
            continue               # silence and noise are not judged
        root, triad, full, bass = same(r, e)
        d = y - x
        got['time'] += d
        got['root'] += d * root
        got['full'] += d * full
        got['exact'] += d * (full and r is not None and e is not None and r[0] == e[0])
        got['bass'] += d * bass
        if triad is not None:
            got['tritime'] += d
            got['triad'] += d * triad
    a, b = [s[0] for s in merged(ref)[1:]], [s[0] for s in merged(est)[1:]]
    used, hit = set(), 0
    for t in a:
        near = [(abs(u - t), i) for i, u in enumerate(b) if i not in used and abs(u - t) <= .25]
        if near:
            used.add(min(near)[1])
            hit += 1
    got.update(changes=len(a), found=len(b), hit=hit)
    return got


def line(got):
    p, r = got['hit'] / max(1, got['found']), got['hit'] / max(1, got['changes'])
    return dict(root=got['root'] / got['time'], triad=got['triad'] / got['tritime'], full=got['full'] / got['time'], exact=got['exact'] / got['time'], bass=got['bass'] / got['time'],
                change=2 * p * r / max(1e-9, p + r), P=p, R=r)


MARGIN = {}          # (take, start): how clearly a chord was read


def doubts(comp, info, found):
    """At each limit for the margin: how much of the time is marked as doubtful, and how often the rest and the marked have root and third right."""
    rows = []
    for i, (n, est) in enumerate(zip(comp, found)):
        if split_of(n) != 'tune':
            continue
        ref = [(s, e, parse(v)) for s, e, v in info[n][1][1]]
        for x in est:
            for r in ref:
                d = min(x[1], r[1]) - max(x[0], r[0])
                if d > 0 and r[2] is not None:
                    root, triad, _, _ = same(r[2], x[2])
                    rows.append((MARGIN[(i, x[0])], d, root and triad is not False))
    m, d, ok = (np.array(v, float) for v in zip(*rows))
    for limit in (.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6):
        u = m < limit
        print(f'   margin under {limit}: {100 * d[u].sum() / d.sum():4.0f} % of the time marked; right: marked {100 * (d * ok)[u].sum() / max(1e-9, d[u].sum()):4.0f} %, the rest {100 * (d * ok)[~u].sum() / d[~u].sum():4.0f} %')


def track(a, jobs):
    """Run chord_track on (notes, beat, origin[, bass line]) jobs; the chords of each."""
    tmp = Path(a.work, 'track-' + str(os.getpid()))
    tmp.mkdir(parents=True, exist_ok=True)
    parts = [[] for _ in range(a.jobs)]
    for i, (notes, beat, origin, *bass) in enumerate(jobs):
        parts[i % a.jobs].append(f'{notes} {tmp / str(i)} {beat:.9f} {origin:.9f} {bass[0] if bass else ""}\n')

    def run(k):
        (tmp / f'jobs{k}').write_text(''.join(parts[k]))
        subprocess.run([a.tracker, str(tmp / f'jobs{k}')], check=True)
    with ThreadPoolExecutor(a.jobs) as pool:
        list(pool.map(run, range(a.jobs)))
    out = []
    for i in range(len(jobs)):
        spans = []
        for row in (tmp / str(i)).read_text().splitlines():
            s, e, root, bass, tones, margin = (row.split() + ['0'])[:6]
            spans.append((float(s), float(e), (int(root), int(bass), frozenset(k for k in range(12) if int(tones) >> k & 1))))
            MARGIN[(len(out), float(s))] = float(margin) if re.fullmatch(r'[-\d.e+]+', margin) else 0.0      # (an older chord_track gives none)
        out.append(spans)
    subprocess.run(['rm', '-rf', str(tmp)])
    return out


def score_notes(ref, est):
    import mir_eval
    hz = lambda m: 440 * 2 ** ((np.asarray(m) - 69) / 12)
    r, e = np.array(ref), np.array(est).reshape(-1, 3)
    match = mir_eval.transcription.match_notes(r[:, :2], hz(r[:, 2]), e[:, :2], hz(e[:, 2]), onset_tolerance=.05, pitch_tolerance=50, offset_ratio=None) if len(e) else []
    return len(match), len(r), len(e)


def label(c):
    return 'none' if c is None else ' '.join(map(str, sorted(c[2])))


def score(a):
    notes_dir = Path(a.work, 'notes-' + a.audio + a.suffix)
    truth = Path(a.work, 'truth')
    truth.mkdir(parents=True, exist_ok=True)
    result, table = {}, collections.defaultdict(lambda: [0, 0, 0])
    names = takes(a.data)
    info = {n: annotations(a.data, n) for n in names}
    read = lambda p: [tuple(map(float, x.split())) for x in open(p)]
    if a.notes:
        for n in names:
            k = score_notes(info[n][0], [x[:3] for x in read(notes_dir / (n + '.txt'))])
            for g in (split_of(n), 'held' if split_of(n) != 'tune' else None):
                if g:
                    for key in (g + ' comp' if n.endswith('comp') else g + ' solo',):
                        table[key] = [x + y for x, y in zip(table[key], k)]
        for g in sorted(table):
            hit, r, e = table[g]
            result['notes ' + g] = dict(F1=2 * hit / (r + e), P=hit / e, R=hit / r)
    comp = [n for n in names if n.endswith('comp')]
    for n in comp:
        if not (truth / (n + '.txt')).exists():
            (truth / (n + '.txt')).write_text(''.join(f'{x[0]:.5f} {x[1]:.5f} {x[2]:.3f} 1\n' for x in info[n][0]))
    modes = [('true notes, beats', truth, 0), ('heard, beats', notes_dir, 0), ('heard, free', notes_dir, 1), ('heard, tempo found', notes_dir, 2)]
    for mode, folder, how in modes:
        jobs = [(folder / (n + '.txt'), *([grid(info[n][2]), (0, 0), (-1, 0)][how])) for n in comp]
        sums, wrong = collections.defaultdict(collections.Counter), collections.Counter()
        found = track(a, jobs)
        if a.show and how == 0:
            print('-- doubts,', mode)
            doubts(comp, info, found)
        for n, est in zip(comp, found):
            ref = [(s, e, parse(v)) for s, e, v in info[n][1][1]]
            got = score_chords(ref, est)
            style = re.match(r'\d\d_([A-Za-z]+)', n)[1]
            for g in (split_of(n), 'held' if split_of(n) != 'tune' else 'none', 'style ' + style):
                if g != 'none' and (not g.startswith('style') or split_of(n) == 'tune'):
                    sums[g].update(got)
            if a.show and split_of(n) == 'tune':
                for s, e, c in ref:
                    here = collections.Counter()
                    for x, y, d in est:
                        here[d] += max(0, min(e, y) - max(s, x))
                    d = here.most_common(1)[0][0] if here and here.most_common(1)[0][1] > 0 else None
                    if c is not None and not same(c, d)[2]:
                        wrong[(label(c), label(d) if d is None or d[0] == c[0] else f'root +{(d[0] - c[0]) % 12}: {label(d)}')] += e - s
        for g, got in sums.items():
            result[f'{mode} | {g}'] = line(got)
        if a.show and how == 0:
            print(f'-- {mode}: longest wrong names on the tuning takes (intervals over the root, seconds)')
            for (r, e), t in wrong.most_common(25):
                print(f'   {r:18s} read as {e:34s} {t:6.1f}')
    old = json.load(open(Path(a.work, a.compare + '.json'))) if a.compare else {}
    for k in result:
        print(f'{k:34s}', '  '.join(f'{m} {100 * v:5.1f}' + (f' ({100 * (v - old[k][m]):+.1f})' if m in old.get(k, {}) else '') for m, v in result[k].items()))
    json.dump(result, open(Path(a.work, a.tag + '.json'), 'w'), indent=1)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['detect', 'score'])
    p.add_argument('--data', required=True)
    p.add_argument('--work', required=True)
    p.add_argument('--audio', default='mic', choices=['mic', 'pickup'])
    p.add_argument('--suffix', default='')
    p.add_argument('--cli')
    p.add_argument('--cli-args', default='')
    p.add_argument('--model')
    p.add_argument('--detector', default='learned')
    p.add_argument('--tracker')
    p.add_argument('--tag', default='last')
    p.add_argument('--compare')
    p.add_argument('--show', action='store_true')
    p.add_argument('--notes', action='store_true', help='score the notes too')
    p.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument('--strokes', help="true_strokes.py's file: score the notes against it")
    a = p.parse_args()
    if a.strokes: STROKES.update(json.load(open(a.strokes)))
    Path(a.work).mkdir(parents=True, exist_ok=True)
    (detect if a.what == 'detect' else score)(a)
