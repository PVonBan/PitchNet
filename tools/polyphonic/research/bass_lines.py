"""The bass track as evidence for the chords (PolyBassModel.h): what bass players play under a chord, and what it is worth.

  python bass_lines.py learn --jazz wjazzd.db --out PolyBassModel.h
  python bass_lines.py score --jazz wjazzd.db --data GUITARSET --work WORK --suffix=-look --tracker chord_track [--more]

learn: the Weimar Jazz Database (Pfleiderer et al. 2017; ODbL, https://jazzomat.hfm-weimar.de) has the bass's pitch on every beat of 438 recorded
solos, and the chords. Walking lines: the bass is on the root less often than in a song, so what is learned here is careful.

score: no public set has real chords played by one musician, a bass beside them and both annotated. GuitarSet has no bass. So each take gets a line made up
under the chords of its SHEET (the player's own chords are what is scored, and they differ), two ways:
  jazz   under each chord, what a real player (of solos not learned from) played under a chord of the same kind and length, moved to its root
  song   roots, fifths and octaves by a drawn pattern, one chord in ten over its third, a step into the next chord now and then
both with 4 % of the notes missing, 3 % wrong, and starts 20 ms apart. And two that should do no harm: `pedal`, the key's first root held throughout, and
`wrong`, the jazz line of the take moved by a random interval: a track that is not this song's. The numbers say what a bass is worth if it plays like these."""
import argparse, collections, re, sqlite3, sys
from pathlib import Path

import numpy as np

import evaluate_guitarset as gs
from fit_chords import roles

KINDS = {'maj': [0, 4, 7], 'maj7': [0, 4, 7, 11], '6': [0, 4, 7, 9], '7': [0, 4, 7, 10], 'm': [0, 3, 7], 'm7': [0, 3, 7, 10], 'm6': [0, 3, 7, 9], 'mj7': [0, 3, 7, 11],
         'm7b5': [0, 3, 6, 10], 'o': [0, 3, 6], 'o7': [0, 3, 6, 9], '+': [0, 4, 8], '+7': [0, 4, 8, 10], 'sus': [0, 5, 7], 'sus7': [0, 5, 7, 10]}


def jazz_chord(s):
    """(root, tones) of a WJD chord, without its extensions; None for no chord, or one over another bass."""
    m = re.fullmatch(r'([A-G])([#b]?)(.*)', s)
    if not m or '/' in s or s == 'NC':
        return None
    root, q = (gs.PC[m[1]] + gs.accidental(m[2])) % 12, m[3]
    if q.startswith('sus'):
        kind = 'sus7' if '7' in q else 'sus'
    elif q.startswith('m7b5'):
        kind = 'm7b5'
    elif q.startswith('o'):
        kind = 'o7' if '7' in q else 'o'
    elif q.startswith('+'):
        kind = '+7' if '7' in q else '+'
    elif q.startswith(('-', 'm')):
        kind = 'mj7' if q[1:2] == 'j' else 'm7' if '7' in q else 'm6' if '6' in q else 'm'
    else:
        kind = 'maj7' if q.startswith('j') else '7' if '7' in q else '6' if '6' in q else 'maj'
    return root, KINDS[kind]


def jazz(db, odd):
    """Every chord of the solos with an odd (or even) number: (tones, the bass's interval over the root on each beat, None where not heard)."""
    out, rows = [], collections.defaultdict(list)
    for melid, chord, bass in sqlite3.connect(f'file:{db}?mode=ro', uri=True).execute('select melid, chord, bass_pitch from beats order by melid, beatid'):
        rows[melid].append((chord, bass))
    for melid, beats in rows.items():
        if melid % 2 != odd or sum(b is not None for _, b in beats) < .5 * len(beats):
            continue
        now = None
        for chord, bass in beats:
            if chord:
                now = jazz_chord(chord)
                if now:
                    out.append((now[1], []))
            if now:
                out[-1][1].append(None if bass is None else (bass - now[0]) % 12)
    return out


def table(chords):
    """Log chances per role against any note: on a chord's first beat, on the others."""
    got, any_, n = np.zeros((2, 6)), np.zeros((2, 6)), [0, 0]
    for tones, line in chords:
        r = roles(tones)
        for i, x in enumerate(line):
            if x is not None:
                k = int(i > 0)
                got[k, r[x]] += 1
                any_[k] += np.bincount(r, minlength=6) / 12
                n[k] += 1
    # (extensions are not in this set's chords: as the seventh)
    got[:, 4], any_[:, 4] = got[:, 3], any_[:, 3]
    return np.log((got + 5) / (any_ + 5)), got / np.array(n)[:, None]


def learn(a):
    t, share = table(jazz(a.jazz, 0))
    f = lambda v: ', '.join(f'{x:.3f}f' for x in v)
    print('share of beats on root, third, fifth, seventh, (seventh), outside\n  first', np.round(share[0], 3), '\n  other', np.round(share[1], 3))
    s = Path(a.out).read_text()
    s = re.sub(r'kFirst\[6\] = \{.*\}', f'kFirst[6] = {{{f(t[0])}}}', s)
    s = re.sub(r'kLater\[6\] = \{.*\}', f'kLater[6] = {{{f(t[1])}}}', s)
    Path(a.out).write_text(s)
    print(s)


def third(tones):
    return 4 if 4 in tones else 3 if 3 in tones else 0


def made(rng, kind, chords, step, origin, bank):
    """A bass line (start, end, midi, level) under (start, end, chord) spans."""
    beats = []                                             # (time, pitch class, length in beats)
    runs = []
    for s, e, c in gs.merged(chords):
        a, b = round((s - origin) / step), round((e - origin) / step)
        if c is not None and b > a:
            runs.append((a, b, c))
    home = runs[0][2][0]
    pattern = [[0], [0, 7], [0, 0, 12, 7], [0, None, 7, None], [0, 0], [0, None, None, None]][rng.integers(6)]
    for i, (a, b, c) in enumerate(runs):
        if kind == 'pedal':
            beats += [(k, home) for k in range(a, b)]
        elif kind == 'song':
            low = third(c[2]) if rng.random() < .1 else 0
            fifth = 7 if 7 in c[2] else 6 if 6 in c[2] else 8 if 8 in c[2] else 7
            for k in range(a, b):
                x = pattern[(k - a) % len(pattern)]
                if x is not None:
                    beats.append((k, (c[0] + (low if x == 0 else fifth if x == 7 else x)) % 12))
            if b - a > 1 and i + 1 < len(runs) and rng.random() < .25:
                beats = [x for x in beats if x[0] != b - 1] + [(b - 1, (runs[i + 1][2][0] + int(rng.choice([-2, -1, 1, 2]))) % 12)]
        else:
            lines = bank[third(c[2]), 10 in c[2]] or bank[third(c[2]), False] or bank[4, False]
            fit = [x for x in lines if len(x) == b - a] or [x for x in lines if len(x) > b - a] or lines
            x = fit[rng.integers(len(fit))]
            beats += [(a + k, (c[0] + v) % 12) for k, v in enumerate((x * (b - a))[:b - a]) if v is not None]
    move = int(rng.integers(1, 12)) if kind == 'wrong' else 0
    out = []
    for k, pc in beats:
        if rng.random() < .04:
            continue
        pc = int(rng.integers(12)) if rng.random() < .03 else pc + move
        t = origin + k * step + rng.normal(0, .02)
        out.append((t, t + step * rng.uniform(.6, 1.0), 28 + (pc - 4) % 12, rng.uniform(.5, 1)))
    return out


def score(a):
    bank = collections.defaultdict(list)
    for tones, line in jazz(a.jazz, 1):
        bank[third(tones), 10 in tones].append(line)
        if 10 in tones:
            bank[third(tones), False].append(line)
    comp = gs.takes(a.data, 'comp')
    info = {n: gs.annotations(a.data, n) for n in comp}
    notes = Path(a.work, 'notes-mic' + a.suffix)
    out = Path(a.work, 'bass')
    out.mkdir(exist_ok=True)
    for kind in ('jazz', 'song', 'pedal', 'wrong'):
        for i, n in enumerate(comp):
            rng = np.random.default_rng([11, i])
            sheet = [(s, e, gs.parse(v)) for s, e, v in info[n][1][0]]
            (out / f'{n}-{kind}.txt').write_text(''.join('%.5f %.5f %.1f %.4f\n' % x for x in made(rng, kind, sheet, *gs.grid(info[n][2]), bank)))
    for free in (False, True) if a.more else (False,):
        base = {}
        for kind in (None, 'jazz', 'song', 'pedal', 'wrong'):
            jobs = [(notes / (n + '.txt'), *((0, 0) if free else gs.grid(info[n][2])), *([out / f'{n}-{kind}.txt'] if kind else [])) for n in comp]
            sums = collections.defaultdict(collections.Counter)
            for n, est in zip(comp, gs.track(a, jobs)):
                ref = [(s, e, gs.parse(v)) for s, e, v in info[n][1][1]]
                got = gs.score_chords(ref, est)
                for g in ('tune' if gs.split_of(n) == 'tune' else 'held',) + ((('style ' + re.match(r'\d\d_([A-Za-z]+)', n)[1]),) if a.more and gs.split_of(n) != 'tune' else ()):
                    sums[g].update(got)
            for g, got in sorted(sums.items()):
                v = gs.line(got)
                if kind is None:
                    base[g] = v
                print(f"{'free ' if free else ''}{g:12s} {kind or 'none':6s}", ' '.join(f'{m} {100 * x:5.1f}' + (f' ({100 * (x - base[g][m]):+.1f})' if kind else '') for m, x in v.items() if m not in 'PR'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('what', choices=['learn', 'score'])
    p.add_argument('--jazz', required=True)
    p.add_argument('--out')
    p.add_argument('--data')
    p.add_argument('--work')
    p.add_argument('--suffix', default='')
    p.add_argument('--tracker')
    p.add_argument('--more', action='store_true', help='by style, and without a beat grid')
    p.add_argument('--jobs', type=int, default=20)
    a = p.parse_args()
    (learn if a.what == 'learn' else score)(a)
