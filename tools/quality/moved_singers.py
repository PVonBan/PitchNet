#!/usr/bin/env python3
"""Singers moved to another key, against the same singers really singing there.

  moved_singers.py VOCALSET_WAVS pitchnet_takes OUT [--take N] [--engine psola|neural]

VocalSet (Wilkins et al. 2018, CC BY 4.0): 20 trained singers, the same scales and arpeggios on the same vowel in C and in F. Each C take is moved by the distance the
singer really went (the median pitch says which) and set beside the F take: the change in the sound that PitchNet makes, against the change the singer makes.
Read over the notes both share the pitch of: the outline of the voice (third-octave bands of its harmonics, level taken out), the breath between the harmonics and the
steadiness measures of vocal_quality.py. 'real' is the singer's other real take, 'moved' PitchNet's: |moved - real| is the error; the yardstick is how much two vowel
takes of one singer at the same pitch (loud and soft left apart) differ."""
import os, subprocess, sys, warnings
import numpy as np, soundfile as sf
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vocal_compare as c, vocal_quality as v


warnings.filterwarnings('ignore', 'Mean of empty slice')
ENGINE = sys.argv[sys.argv.index('--engine') + 1] if '--engine' in sys.argv else 'psola'
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')          # (the models are read from here)


def read(p, sr=44100):
    x, r = sf.read(p, always_2d=True); assert r == sr; return x.mean(1)


def look(x):
    """the sound by pitch: {semitone: (outline dB in bands, breath dB in bands)}"""
    L = c.look(x, 44100)
    if L is None: return {}
    m = np.round(69 + 12 * np.log2(L['f'] / 440)); loud = L['voice'] > .02 * np.percentile(L['voice'], 95); r = {}
    for k in np.unique(m[loud]):
        w = loud & (m == k)
        if w.sum() < 12: continue
        f = L['f'][w]; o = L['o'][w]; hz = f[:, None] * np.arange(1, o.shape[1] + 1); g = np.geomspace(200, 9000, 17)
        band = np.array([10 * np.log10(np.mean(np.where((hz >= a) & (hz < b), 10 ** (o / 10), 0).sum(1)) / (b - a) + 1e-16) for a, b in zip(g, g[1:])]); n = 10 * np.log10(np.median(L['noise'][w], 0) + 1e-16); lev = 10 * np.log10(np.mean(L['voice'][w]))
        r[int(k)] = (np.where(band > -150, band - lev, np.nan), n - lev)
    return r


def apart(a, b):
    """outline and breath difference over the pitches both hold"""
    both = sorted(set(a) & set(b))
    if len(both) < 2: return None
    d = np.array([a[k][0] - b[k][0] for k in both]); d = d - np.nanmean(d, 1, keepdims=True); n = np.array([a[k][1] - b[k][1] for k in both]); return np.nanmean(d, 0), np.nanmean(n, 0)


def one(j):
    src, real, take, folder = j; name = os.path.basename(src)[:-4]; x, y = read(src), read(real); px, py = [v.pitch(c.resample_poly(q, 160, 441)) for q in (x, y)]
    if min(px[1].sum(), py[1].sum()) < 100: return None
    st = int(round(12 * np.log2(np.median(px[0][px[1]]) / np.median(py[0][py[1]]))))
    if not 2 <= abs(st) <= 9: return name, st
    tail = f'{name}_{ENGINE}_{st}.wav'; found = lambda: [f for f in os.listdir(folder) if f.endswith(tail)]
    if not found(): subprocess.run([take, '--engines', ENGINE, '--shifts', str(st), '--seconds', '60', '--keep', folder, src], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    got = found()
    if not got: return name, 'not moved', st
    m = read(os.path.join(folder, got[0])); A, B, S = look(m), look(y), look(x); r = apart(A, B)
    if r is None: return name, 'no pitch shared', st
    q = [v.measure(z, 44100) for z in (x, m, y)]; same = apart(S, B)
    return dict(name=name, st=st, outline=r[0], breath=r[1], stay=None if same is None else same, q=q)


if __name__ == '__main__':
    wavs, take, folder = sys.argv[1:4]; n = int(sys.argv[sys.argv.index('--take') + 1]) if '--take' in sys.argv else 0; os.makedirs(folder, exist_ok=True)
    fs = sorted(f for f in os.listdir(wavs) if '_c_' in f and os.path.exists(os.path.join(wavs, f.replace('_c_', '_f_', 1)))); fs = fs[::max(1, len(fs) // n)] if n else fs
    two = [(os.path.join(wavs, f), os.path.join(wavs, f.replace('_c_', '_f_', 1)), take, folder) for f in fs]                       # both ways: C to F, and F to C
    with Pool(18) as p: R = p.map(one, two + [(b, a, t, d) for a, b, t, d in two], 1)
    good = [r for r in R if isinstance(r, dict)]; print(len(fs), 'pairs,', len(good), 'read; left out:', [r for r in R if r and not isinstance(r, dict)][:6])
    size = lambda z: float(np.sqrt(np.nanmean(np.square(z))))
    for lab, pick in (('up', lambda r: r['st'] > 0), ('down', lambda r: r['st'] < 0)):
        g = [r for r in good if pick(r)]
        if not g: continue
        print(f"\n{lab}: {len(g)} takes, {np.median([r['st'] for r in g]):+.0f} st"); O = np.array([r['outline'] for r in g]); N = np.array([r['breath'] for r in g]); T = [r['stay'] for r in g if r['stay']]
        print('outline off, dB: each take %.1f, what they have in common %.1f' % (np.median([size(o) for o in O]), size(np.nanmean(O, 0))), '| the two real takes at shared pitches %.1f, in common %.1f' % (np.median([size(t[0]) for t in T]), size(np.nanmean([t[0] for t in T], 0))) if T else '')
        print('  by band from 200 Hz to 9 kHz:', *('%+.1f' % z for z in np.nanmean(O, 0))); print('breath, moved less real, dB (400-1200-3000-8000-12000 Hz):', *('%+.1f' % z for z in np.nanmedian(N, 0)), '| two real takes:', *('%+.1f' % z for z in np.nanmedian([t[1] for t in T], 0)) if T else '')
        for k in g[0]['q'][0]:
            s, m, y = [np.array([r['q'][i].get(k, np.nan) for r in g], float) for i in range(3)]; print(f'  {k:13s} as sung {np.nanmedian(s):7.2f}  moved {np.nanmedian(m):7.2f}  really sung there {np.nanmedian(y):7.2f}   moved less real {np.nanmedian(m - y):+.2f} (take to take {np.nanpercentile(abs(s - y), 50):.2f})')
