"""Score the hit finder (PolyHits.cpp) on grooves made of recorded drums with known times.

    python evaluate_hits.py KIT --cli hitcli [--count 40]

KIT: a kit's folder, --which its layout (kit_of): virtuosity, drs, muldjord, rusty or swirly, the open kits of the Sticks plug-in. Grooves of kick, snare with quiet ghost notes,
hi-hats or ride, crashes and tom fills, played by a hand (6 ms rms, its limbs 3 ms apart), over the kit's own ringing. Drums
struck within 15 ms of each other are one hit. A hit no louder than what already rings in every band does not count either
way. `quiet`: 20 dB or more under the groove's loudest.
"""
import argparse, glob, re, subprocess, tempfile
import numpy as np, soundfile as sf
FS = 44100


def start_of(x):
    d = np.abs(np.diff(x)); p = d[:int(.1 * FS)].max(); return int(np.argmax(d > .1 * p))


def kit_of(root, which):
    """The drums of a kit by file name, one microphone (or an overhead pair's left) each. All CC0 or CC BY 4.0; only read."""
    F = [f for e in ('wav', 'flac') for f in glob.glob(f'{root}/**/*.{e}', recursive=True) if '_to_delete' not in f]
    def G(pattern, loud=None):
        out = [f for f in F if re.search(pattern, f)]
        if loud is None or not out: return sorted(out)
        level = lambda f: int((re.search(r'_vl(\d+)', f) or re.search(r'/(\d+)-', f) or [0, 0])[1]); v = sorted({level(f) for f in out}); a, b = v[int(loud[0] * (len(v) - 1))], v[int(loud[1] * (len(v) - 1))]
        return sorted(f for f in out if a <= level(f) <= b)
    hard, soft = (.5, 1), (.1, .35)
    if which == 'virtuosity':
        return dict(kick=G('/mid/kick/'), snare=G('/mid/snare/.*center_vl', hard), ghost=G('/mid/snare/.*center_vl', soft), closed=G('/mid/hh/.*closed'), half=G('/mid/hh/.*half'), open=G('/mid/hh/.*open'), ride=G('/mid/ride/'), crash=G('/mid/crash/'), tom=G('/mid/[hl]tom/'))
    if which == 'drs':
        q = lambda d, l=None: G(rf'/{d}/\d+-.*-OHL', l)
        return dict(kick=q('Kdrum_with_contact'), snare=q('Snare', hard), ghost=q('Snare', soft), closed=q('Hihat_closed'), half=q('Hihat_semi_open'), open=q('Hihat_open'), ride=q('Ride_shank') or q('Ride.*'), crash=q('Crash_(left|right)_(shank|tip|whisker)'), tom=q('Tom[123]'))
    if which == 'muldjord':
        q = lambda d, l=None: G(rf'/{d}/\d+-.*-OHL', l)
        return dict(kick=q('Kdrum[LR]'), snare=q('Snare', hard), ghost=q('Snare', soft), closed=q('HihatClosed'), half=q('HihatOpen', (0, .4)), open=q('HihatOpen', hard), ride=q('Ride[LR]'), crash=q('Crash[LR]'), tom=q('Tom[1234]'))
    if which == 'rusty':
        return dict(kick=G('/kick_24/kick/oh/'), snare=G('/snare_14/center/oh/', hard), ghost=G('/snare_14/center/oh/', soft), closed=G('/hihat_14/tc_s/oh/'), half=G('/hihat_14/(hc|h[12o]|qo?|ho)_s/oh/') or G('/hihat_14/[^/]*/oh/'), open=G('/hihat_14/o[^/]*/oh/') or G('/hihat_14/[^/]*/oh/'), ride=G('/ride[^/]*/.*oh/'), crash=G('/crash[^/]*/.*oh/'), tom=G(r'/tom_\d+/center/oh/'))
    if which == 'swirly':                                       # a brush kit: much softer starts
        q = lambda d, l=None: G(rf'/Samples/{d}/', l)
        return dict(kick=q('kick') or q('.*kick'), snare=q('snare_main', hard), ghost=q('snare_main', soft), closed=q('hat_tight'), half=q('hat_half'), open=q('hat_open'), ride=q('ride'), crash=q('crash'), tom=q('.*tom[^/]*'))
    raise SystemExit('which kit?')


def main():
    ap = argparse.ArgumentParser(description=__doc__); ap.add_argument('kit'); ap.add_argument('--cli', required=True); ap.add_argument('--count', type=int, default=40); ap.add_argument('--keep'); ap.add_argument('--least', type=float, default=0); ap.add_argument('--misses', action='store_true'); ap.add_argument('--first', type=int, default=0); ap.add_argument('--how', default=''); ap.add_argument('--dump'); ap.add_argument('--which', default='virtuosity'); a = ap.parse_args()
    drums = kit_of(a.kit, a.which)
    assert all(drums.values()), {k: len(v) for k, v in drums.items()}
    seen = {}
    tot = dict(tp=0, truth=0, det=0, quiet=0, quiet_tp=0); err = []; miss = {}; false = {}; stood = []; stand = []
    rowsout = []
    for i in range(a.first, a.first + a.count):
        rng = np.random.default_rng([7, i]); bpm = rng.uniform(70, 180); s16 = 15 / bpm; T = 10.; x = np.zeros(int((T + 1) * FS)); ev = []
        ride = rng.random() < .3; sixteen = rng.random() < .35 and bpm < 120; swing = rng.random() < .25; kicks = rng.random(16) < .28; kicks[0] = True; hats = ['closed', 'closed', 'half', 'ride'][3 if ride else rng.integers(3)]; ghosts = rng.random(16) < rng.uniform(0, .4)
        n = 0
        while .2 + n * s16 < T - .3:
            t = .2 + n * s16 + rng.normal(0, .006) + (s16 / 3 * 1.0 if swing and n % 4 == 2 else 0); k = n % 16; fill = (n // 16) % 4 == 3 and k >= 12
            put = lambda d, g=0.: ev.append((t + rng.normal(0, .003), d, g + rng.normal(0, 1.5)))
            if fill: put('tom')
            else:
                if kicks[k]: put('kick')
                if k in (4, 12): put('snare')
                elif ghosts[k]: put('ghost')
                if k % 2 == 0 or sixteen: put('open' if k == 14 and rng.random() < .3 else hats, -3)
            if n and n % 64 == 0: put('crash')
            n += 1
        truth, parts = [], []
        for t, d, g in ev:
            f = drums[d][rng.integers(len(drums[d]))]
            if f not in seen:
                y, fs = sf.read(f); y = y.mean(1) if y.ndim > 1 else y
                if fs != FS:
                    from scipy.signal import resample_poly; from math import gcd
                    q = gcd(fs, FS); y = resample_poly(y, FS // q, fs // q)
                seen[f] = (y[:3 * FS], start_of(y))
            y, s = seen[f]; at = max(0, int(t * FS)); m = min(len(y) - s, len(x) - at); x[at:at + m] += y[s:s + m] * 10 ** (g / 20); truth.append((at, np.abs(y).max() * 10 ** (g / 20), d)); parts.append((at, y[s:s + int(.02 * FS)] * 10 ** (g / 20)))
        def heard(at, y):
            w = np.hanning(2 * len(y))[len(y):]; m = x[at:at + len(y)]; y = y[:len(m)]; w = w[:len(m)]; A, B = (np.abs(np.fft.rfft(z * w)) ** 2 for z in (y, m - y)); f = np.fft.rfftfreq(len(y), 1 / FS)
            return any(A[(f >= lo) & (f < hi)].sum() > B[(f >= lo) & (f < hi)].sum() for lo, hi in ((0, 150), (150, 600), (600, 2500), (2500, 7000), (7000, 20000)))
        truth = [(*t, heard(*q)) for t, q in zip(truth, parts)]
        truth.sort(); loud = max(p for _, p, _, _ in truth); hits = []
        for at, p, d, h in truth:
            if hits and at - hits[-1][0] < .015 * FS: hits[-1][1] = max(p, hits[-1][1]); hits[-1][2] += '+' + d; hits[-1][3] |= h
            else: hits.append([at, p, d, h])
        x = x / np.abs(x).max() * .8
        if a.keep: sf.write(f'{a.keep}/groove{i}.wav', x, FS)
        with tempfile.NamedTemporaryFile() as h:
            x.astype('<f4').tofile(h.name); out = subprocess.run([a.cli, h.name] + a.how.split(), capture_output=True, text=True, check=True).stdout.split('\n')
        rows = [l.split() for l in out if l and float(l.split()[1]) >= a.least]; det = [int(q[0]) for q in rows]; hit = [float(q[1]) for q in rows]; used = set()
        for at, p, d, h in hits:
            q = p < loud * .1; tot['truth'] += h; tot['quiet'] += q and h; c = [j for j in range(len(det)) if j not in used and abs(det[j] - at) < .025 * FS]
            if c: j = min(c, key=lambda j: abs(det[j] - at)); used.add(j); tot['tp'] += h; tot['det'] -= not h; tot['quiet_tp'] += q and h; err.append((det[j] - at) / FS * 1000)
            elif h: miss[d] = miss.get(d, 0) + 1
        tot['det'] += len(det)
        if a.dump: rowsout += [[j in used] + list(map(float, rows[j][2:])) for j in range(len(det)) if not any(abs(det[j] - q[0]) < .025 * FS and not q[3] for q in hits)]
        for j in set(range(len(det))) - used:
            last = [h for h in hits if h[0] <= det[j] + .025 * FS]; w = (last[-1][2].split('+')[0], int(min(200, (det[j] - last[-1][0]) / FS * 1000) // 25) * 25) if last else ('none', 0); false[w] = false.get(w, 0) + 1; stood.append(hit[j])
        stand += [hit[j] for j in used]
    if a.dump: np.save(a.dump, np.array(rowsout, float))
    e = np.array(err); r, p = tot['tp'] / tot['truth'], tot['tp'] / max(1, tot['det'])
    print(f"hits {tot['truth']}  found {r:.3f}  right {p:.3f}  F1 {2 * r * p / (r + p):.3f}  quiet ones {tot['quiet_tp']}/{tot['quiet']}  time off: median {np.median(e):+.2f} ms, 95 % within {np.percentile(np.abs(e), 95):.1f} ms")
    if a.misses: print(sorted(miss.items(), key=lambda z: -z[1])[:14]); print('false, by the drum before and how long after it (ms):', sorted(false.items(), key=lambda z: -z[1])[:16]); print('strength: real', np.round(np.percentile(stand, [5, 10, 25, 50]), 2), 'false', np.round(np.percentile(stood, [50, 75, 90, 95]), 2))


if __name__ == '__main__': main()
