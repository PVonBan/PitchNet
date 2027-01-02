"""Notes found in real recordings of other instruments than the guitar, against what was played.

  python evaluate_real.py --sets SETS --work WORK --cli polyphonic_cli --model notenet.onnx --tag NAME [--compare NAME] [--only urmp,tinysol,musicnet] [--held]

SETS holds (fetched from Hugging Face; each licence is the original's):
  urmp/      44 pieces for two to five players, each recorded alone: violin, viola, cello, bass, flute, oboe, clarinet, sax, bassoon, trumpet, horn, trombone,
             tuba; every note annotated by hand (Li et al. 2018). Scored as solos (one player) and as the whole ensemble.
  tinysol/   2,913 single notes of 14 instruments, three loudnesses (Cella et al. 2020, CC BY 4.0). Joined into lines of eight notes.
  musicnet/  concert recordings of chamber music (Thickstun et al. 2017, CC BY 4.0). Labels aligned by machine: starts within 100 ms count here.

Held back, never tuned or trained on: URMP pieces whose number divides by 3, TinySOL's fold 4, MusicNet's own test pieces and every fifth other one.
found / right among those reported / F1, start within 50 ms and pitch within 50 cents; what the misses are: an octave (or twelfth) of a played note, a start that
is off, a note cut in two."""
import argparse, collections, csv, io, json, os, re, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, mir_eval, soundfile as sf

NAMES = dict(vn='violin', va='viola', vc='cello', db='double bass', fl='flute', ob='oboe', cl='clarinet', sax='sax', bn='bassoon', tpt='trumpet', hn='horn', tbn='trombone', tba='tuba')
hz = lambda m: 440 * 2 ** ((np.asarray(m, float) - 69) / 12)
midi = lambda f: 69 + 12 * np.log2(np.asarray(f, float) / 440)


def urmp(root):
    for d in sorted(p for p in Path(root, 'urmp').iterdir() if re.match(r'\d\d_', p.name) and len(list(p.glob('AuSep*.wav'))) == len(list(p.glob('Notes_*.txt'))) > 0 and list(p.glob('AuMix*.wav'))):
        held, every = int(d.name[:2]) % 3 == 0, []
        for f in sorted(d.glob('Notes_*.txt')):
            k, inst = re.match(r'Notes_(\d)_([a-z]+)_', f.name).groups()
            n = np.array([list(map(float, x.split())) for x in open(f) if x.strip()]); n = np.c_[n[:, 0], n[:, 0] + n[:, 2], midi(n[:, 1])]; every.append(n)
            yield dict(set='urmp', name=f'{d.name}-{k}', group='solo ' + NAMES[inst], wav=next(d.glob(f'AuSep_{k}_*.wav')), notes=n, held=held, tol=.05)
        yield dict(set='urmp', name=d.name + '-mix', group=f'ensemble of {len(every)}', wav=next(d.glob('AuMix*.wav')), notes=np.concatenate(every), held=held, tol=.05)


def tinysol(root, work):
    """Lines of eight notes of one instrument and loudness, some overlapping as a phrase does."""
    import pyarrow.parquet as pq
    out = Path(work, 'tinysol'); out.mkdir(parents=True, exist_ok=True)
    if not (out / 'list.json').exists():
        by = collections.defaultdict(list)
        for f in sorted(Path(root, 'tinysol', 'data').glob('*.parquet')):
            for b in pq.ParquetFile(f).iter_batches(64):
                for r in b.to_pylist():
                    m = re.search(r'-([A-G]#?)(\d)-(pp?|m[pf]|ff?)-', os.path.basename(r['path']))
                    if not m: print('left out', r['path']); continue
                    x, sr = sf.read(io.BytesIO(r['audio']['bytes'])); x = x if x.ndim == 1 else x.mean(1)
                    by[r['instrument'], m[3], r['fold']].append((12 * (int(m[2]) + 1) + 'C C# D D# E F F# G G# A A# B'.split().index(m[1]), x.astype(np.float32), sr))
        rows = []
        for (inst, loud, fold), notes in sorted(by.items()):
            rng = np.random.default_rng(len(notes)); rng.shuffle(notes); sr = notes[0][2]
            for q in range(0, len(notes) - 3, 8):
                y, t, ref = np.zeros(int(14 * sr), np.float32), .3, []
                for m, x, _ in notes[q:q + 8]:
                    e = np.abs(x); on = int(np.argmax(e > .06 * e.max())); d = float(rng.uniform(.5, 1.5)); k = min(len(x) - on, int(d * sr)); x = x[max(0, on - 200):on + k].copy(); n = min(len(x), int(.03 * sr)); x[-n:] *= np.linspace(1, 0, n)
                    a = int(t * sr); y[a:a + len(x)] += x[:len(y) - a]; on = a + min(on, 200); ref.append((on / sr, on / sr + k / sr, m)); t = on / sr + k / sr + float(rng.choice([0, 0, .05, .3]))
                name = re.sub(r'\W', '_', f'{inst}-{loud}-{fold}-{q // 8}'); sf.write(out / (name + '.wav'), y[:int((t + .5) * sr)], sr, subtype='FLOAT'); rows.append((name, inst.lower(), loud, int(fold), ref))
        json.dump(rows, open(out / 'list.json', 'w'))
    for name, inst, loud, fold, ref in json.load(open(out / 'list.json')):
        yield dict(set='tinysol', name=name, group='notes ' + inst, wav=out / (name + '.wav'), notes=np.array(ref), held=fold == 4, tol=.05)


PROGRAM = {1: 'piano', 7: 'harpsichord', 41: 'violin', 42: 'viola', 43: 'cello', 44: 'bass', 61: 'horn', 69: 'oboe', 71: 'bassoon', 72: 'clarinet', 74: 'flute'}


def musicnet(root, work):
    """A minute of each piece, from its half minute."""
    out = Path(work, 'musicnet'); out.mkdir(parents=True, exist_ok=True)
    for k, f in enumerate(sorted(Path(root, 'musicnet', 'data').rglob('*.csv'))):
        w = f.with_suffix('.wav')
        if not f.stem.isdigit() or not w.exists(): continue
        cut, info = out / w.name, sf.info(w); rows = list(csv.DictReader(open(f))); a = 30 if info.duration > 95 else 0
        n = np.array([(int(r['start_time']) / 44100 - a, int(r['end_time']) / 44100 - a, int(r['note']), int(r['instrument'])) for r in rows])
        if not cut.exists(): x, sr = sf.read(w, start=int(a * info.samplerate), frames=int(60 * info.samplerate)); sf.write(cut, x if x.ndim == 1 else x.mean(1), sr, subtype='PCM_16')
        n = n[(n[:, 0] >= 0) & (n[:, 0] < 59.5)]; who = sorted({PROGRAM.get(int(i), str(int(i))) for i in n[:, 3]})
        if len(n): yield dict(set='musicnet', name=f.stem, group='concert ' + ('piano' if who == ['piano'] else 'with piano' if 'piano' in who else 'solo strings' if len(who) == 1 and who[0] in ('violin', 'cello') else 'solo flute' if who == ['flute'] else
                              'strings' if set(who) <= {'violin', 'viola', 'cello', 'bass'} else 'winds and strings'), wav=cut, notes=n[:, :3], held='test' in str(f) or k % 5 == 0, tol=.1)


def load(a):
    sets = a.only.split(','); r = []
    if 'urmp' in sets: r += list(urmp(a.sets))
    if 'tinysol' in sets: r += list(tinysol(a.sets, a.work))
    if 'musicnet' in sets: r += list(musicnet(a.sets, a.work))
    return r


def detect(a, t, extra=()):
    out = Path(a.work, 'notes-' + a.tag); out.mkdir(parents=True, exist_ok=True); j = out / (t['set'] + '-' + t['name'] + '.json')
    if not j.exists():
        tmp = j.with_suffix('.tmp'); subprocess.run(list(map(str, [a.cli, t['wav'], '--detector', 'learned', '--model', a.model, '--notes-only', '--json', tmp, *a.cli_args.split(), *extra])), check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); tmp.rename(j)
    d = json.load(open(j)); h = d['hop'] / d['sampleRate']
    return np.array(sorted((q['start'] * h, (q['end'] + 1) * h, float(midi(np.median(q['f0'])))) for q in d['notes'] if q['active'] and q['f0'])).reshape(-1, 3)


LATE = collections.defaultdict(list)


def score(t, e):
    r = t['notes']; got = collections.Counter(played=len(r), reported=len(e))
    k = mir_eval.transcription.match_notes(r[:, :2], hz(r[:, 2]), e[:, :2], hz(e[:, 2]), onset_tolerance=t['tol'], offset_ratio=None) if len(e) else []
    got['right'] = len(k); R, E = {i for i, _ in k}, {j for _, j in k}
    for i, x in enumerate(r):
        o = int(x[2] // 6) * 6; got[f'there {o}'] += 1; got[f'hit {o}'] += i in R
    def roll(n):
        g = np.zeros((int(max(r[:, 1].max(), e[:, 1].max() if len(e) else 0) / .01) + 2, 128), bool)
        for x in n: g[int(x[0] / .01):int(x[1] / .01) + 1, int(np.clip(round(x[2]), 0, 127))] = True
        return g
    A, B = roll(r), roll(e); got.update(**{'time both': int((A & B).sum()), 'time played': int(A.sum()), 'time reported': int(B.sum())})
    near = mir_eval.transcription.match_notes(r[:, :2], hz(r[:, 2]), e[:, :2], hz(e[:, 2]), onset_tolerance=.3, offset_ratio=None) if len(e) else []
    got['found anywhere'] = len(near); LATE[t['group']] += [1000 * (e[j, 0] - r[i, 0]) for i, j in near]
    for j in set(range(len(e))) - E:
        x = e[j]; over = r[(r[:, 0] < x[1]) & (r[:, 1] > x[0])]; iv = np.round(np.abs(over[:, 2] - x[2]))
        got['extra: ' + ('same pitch, other start' if (iv == 0).any() else 'octave or twelfth' if np.isin(iv, (12, 19, 24)).any() else 'a semitone off' if (iv == 1).any() else 'else')] += 1
    return got


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for v in ('sets', 'work', 'cli', 'model', 'tag'): p.add_argument('--' + v, required=True)
    p.add_argument('--compare'); p.add_argument('--where', action='store_true'); p.add_argument('--only', default='urmp,tinysol,musicnet'); p.add_argument('--held', action='store_true', help='the recordings held back too'); p.add_argument('--cli-args', default=''); p.add_argument('--jobs', type=int, default=20)
    a = p.parse_args(); takes = [t for t in load(a) if a.held or not t['held']]
    with ThreadPoolExecutor(a.jobs) as pool: found = list(pool.map(lambda t: detect(a, t), takes))
    sums = collections.defaultdict(collections.Counter)
    for t, e in zip(takes, found):
        for g in (t['group'], 'all ' + t['set']): sums[('held ' if t['held'] else '') + g].update(score(t, e))
    res = {}
    old = json.load(open(Path(a.work, 'real-' + a.compare + '.json'))) if a.compare else {}
    print(f"{'':30s} played  found  right     F1   any start  sounding | of those reported, extra")
    for g, c in sorted(sums.items()):
        P, R = c['right'] / max(1, c['reported']), c['right'] / c['played']; F = 2 * c['right'] / (c['played'] + c['reported']); res[g] = dict(P=P, R=R, F=F)
        print(f"{g:30s} {c['played']:6d}  {100 * R:5.1f}  {100 * P:5.1f}  {100 * F:5.1f}" + (f" ({100 * (F - old[g]['F']):+.1f})" if g in old else '') + f"   {100 * c['found anywhere'] / c['played']:5.1f}  {200 * c['time both'] / max(1, c['time played'] + c['time reported']):5.1f} | " + '; '.join(f'{k[7:]} {100 * v / max(1, c["reported"]):.1f}' for k, v in c.most_common() if k.startswith('extra')))
    if a.where:
        print('how late the starts are, ms (10, 25, 50, 75, 90 % of them)')
        for g, v in sorted(LATE.items()): print(f'{g:30s}', *(f'{x:5.0f}' for x in np.percentile(v, [10, 25, 50, 75, 90])))
        print('found, by pitch (half octaves from the MIDI note given)')
        for g, c in sorted(sums.items()): print(f'{g:30s}', '  '.join(f"{o}: {100 * c[f'hit {o}'] / c[f'there {o}']:.0f} ({c[f'there {o}']})" for o in range(18, 120, 6) if c[f'there {o}']))
    json.dump(res, open(Path(a.work, 'real-' + a.tag + '.json'), 'w'))
