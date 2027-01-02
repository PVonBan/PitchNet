"""One note of a guitar chord moved, against the same guitar's real note at the pitch it lands on.
  python moved_in_chord.py LIB --cli polyphonic_cli --model notenet.onnx [--each 60] --run "before=--breath 0" --run "now=--breath 1" [--keep DIR]
LIB: make_library.py's folder; real recorded guitars only. Strummed chords of real notes; one note moves. Its new sound is what the render holds beyond the chord's
other notes, which are known exactly.
  tone, bright, breath  as in moved_notes.py; `another`: two real neighbouring notes of the guitar against each other
  others                what the edit did to the rest of the chord is in these too: the same readings with the note left where it was ("unmoved") say how much"""
import argparse, collections, json, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, soundfile as sf
from chords import guitar_chord
from make_hard_corpus import Library
from note_sound import look, against

SR, LONG = 44100, 1.5


def one(job):
    L, seed, a, runs = job; rng = np.random.default_rng(seed); inst = a.guitars[seed % len(a.guitars)]; lo, hi = L.range[inst]
    for _ in range(50):
        ch = [m for m in guitar_chord(rng) if lo < m < hi]; g = int(rng.integers(len(ch))) if ch else 0; st = int(rng.choice([-5, -3, -2, -1, 1, 2, 3, 5]))
        if len(ch) > 3 and lo < ch[g] + st < hi - 1 and ch[g] + st not in ch: break
    else: return None
    note = lambda m: L.note(np.random.default_rng(seed + int(m)), inst, m, LONG, 0)
    gap = float(rng.uniform(.004, .03)); n = int((LONG + .6) * SR); stems = np.zeros((len(ch), n)); at = [int((.2 + i * gap) * SR) for i in range(len(ch))]; lev = 10 ** (rng.uniform(-6, 0, len(ch)) / 20)
    for i, m in enumerate(ch): y = note(m) * lev[i]; stems[i, at[i]:at[i] + len(y)] += y[:n - at[i]]
    mix = stems.sum(0); k = .7 / abs(mix).max(); rest = (mix - stems[g]) * k; real, other = (look(note(ch[g] + st + q), ch[g] + st + q) for q in (0, 1)); out = {}
    if real is None or other is None: return None
    with tempfile.TemporaryDirectory() as t:
        sf.write(t + '/x.wav', mix * k, SR, subtype='FLOAT'); run = lambda *c: subprocess.run([a.cli, t + '/x.wav', '--detector', 'learned', '--model', a.model, '--json', t + '/n.json', *c], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        run('--notes-only'); d = json.load(open(t + '/n.json')); h = d['hop'] / SR
        hit = [i for i, q in enumerate(d['notes']) if q['active'] and q['f0'] and abs(69 + 12 * np.log2(np.median(q['f0']) / 440) - ch[g]) < .6 and q['end'] * h > .6]
        if not hit: return None
        for name, extra in runs:
            run('--take-background', *extra.split(), '--out', t + '/y.wav', *sum((['--edit', f'{i}:{st}'] for i in hit), [])); y = sf.read(t + '/y.wav', always_2d=True)[0].mean(1)[:n]
            if a.keep: sf.write(f'{a.keep}/{seed:03d}-{inst}-{st:+d}-{name}.wav', y, SR)
            r = np.zeros(n); r[:len(y)] = y; p = look((r - rest)[at[g]:], ch[g] + st)
            if p is not None: out[name] = against(p, real)
    out['another'] = against(other, real); return inst, st, out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('lib'); ap.add_argument('--cli', required=True); ap.add_argument('--model', required=True); ap.add_argument('--run', action='append', required=True); ap.add_argument('--each', type=int, default=60); ap.add_argument('--keep'); ap.add_argument('--jobs', type=int, default=18)
    a = ap.parse_args(); L = Library(a.lib, 'train'); T = Library(a.lib, 'test')
    for x in ('by', 'family', 'range'): getattr(L, x).update(getattr(T, x))
    a.guitars = [i for i in ('nylon', 'eguitar_black', 'eguitar_green', 'eguitar_emily', 'aguitar_shiny', 'eguitar_shiny') if i in L.by]; runs = [r.split('=', 1) for r in a.run]
    with ThreadPoolExecutor(a.jobs) as p: R = [r for r in p.map(one, [(L, s, a, runs) for s in range(a.each * len(a.guitars))]) if r]
    names = [n for n, _ in runs] + ['another']; R = [r for r in R if all(n in r[2] for n in names)]; print(len(R), 'chords; each: tone / bright / breath, dB (breath: the middle one, and its size)')
    for lab, q in [('all', R)] + [(i, [r for r in R if r[0] == i]) for i in a.guitars] + [(f'{s:+d} st', [r for r in R if r[1] == s]) for s in (-5, -3, -2, -1, 1, 2, 3, 5)]:
        if q: print(f'{lab:14s} {len(q):4d}  ' + '   '.join(f'{n}: ' + (lambda v: f'{np.median(v[:, 0]):4.1f} {np.median(v[:, 1]):+4.1f} {np.median(v[:, 2]):+6.1f} ({np.median(abs(v[:, 2])):4.1f})')(np.array([r[2][n] for r in q])) for n in names))
