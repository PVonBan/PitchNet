"""Pitches found in singers and jazz bass, for what evaluate_real.py cannot score by notes.

  python evaluate_voices.py --sets SETS --work WORK --cli polyphonic_cli --model notenet.onnx --tag NAME [--compare NAME] [--held]

SETS/choir      Choral Singing Dataset and Cantoria (Cuesta et al., CC BY 4.0): every singer recorded alone, with a pitch track. Scored alone, and four together (one
                of each part, as loud as recorded). Sung notes have no agreed start, so moments are scored: every 20 ms, each singer's pitch against the pitches found,
                within 50 cents. found / right / F1, and what the wrong ones are.
SETS/filobass   48 jazz bass parts (Riley & Dixon 2023) with their notes: a minute of each from its minute; separated from a mix, so bleed is in them. Measured only,
                never learned from. By notes: start within 50 ms, pitch within 50 cents.
Held back: in the choir everything from Cantoria whose song is LBM or EJB, in the bass every third."""
import argparse, collections, json, re, subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, soundfile as sf
from evaluate_real import detect, midi, score

CUT = 60


def track(f, secs):
    x = [l.replace(',', ' ').split() for l in open(f)]; x = np.array([list(map(float, r[:2])) for r in x if len(r) >= 2 and re.match(r'[-\d.]', r[0])])
    at = np.arange(0, secs, .02); k = np.clip(np.searchsorted(x[:, 0], at), 0, len(x) - 1); return np.where((x[k, 1] > 0) & (abs(x[k, 0] - at) < .03), x[k, 1], 0)


def choir(a):
    out = Path(a.work, 'choir'); out.mkdir(parents=True, exist_ok=True); songs = collections.defaultdict(dict)
    for w in sorted(Path(a.sets, 'choir', 'train').rglob('*.wav')):
        m = re.match(r'CSD_(\w\w)_(\w+)_(\d)$', w.stem) or re.match(r'Cantoria_(\w+)_([SATB])()$', w.stem)
        f = [q for q in sorted(w.parent.glob(w.stem + '*')) if q.suffix in ('.f0', '.csv')] + [q for q in sorted(w.parent.glob(w.stem + '*crepe*'))]
        if m and f: songs[m[1] + m[3]][m[2][0].upper()] = (w, f[-1])
    for song, parts in sorted(songs.items()):
        held, xs, fs = song[:3] in ('LBM', 'EJB'), [], []
        for p, (w, f) in sorted(parts.items()):
            sr = sf.info(w).samplerate; x = sf.read(w, start=5 * sr, frames=CUT * sr, always_2d=True)[0].mean(1); g = track(f, 5 + CUT)[250:250 + int(50 * len(x) / sr)]; n = f'{song}-{p}'
            lev = np.array([np.sqrt(np.mean(x[max(0, int((i * .02 - .02) * sr)):int((i * .02 + .02) * sr) + 1] ** 2)) for i in range(len(g))]); g = np.where(lev > .03 * np.percentile(lev, 95), g, 0)
            if not (out / (n + '.wav')).exists(): sf.write(out / (n + '.wav'), x, sr)
            xs.append(x); fs.append(g); yield dict(set='choir', name=n, group='one singer, ' + dict(S='soprano', A='alto', T='tenor', B='bass')[p], wav=out / (n + '.wav'), f0=[g], held=held)
        if len(xs) == 4:
            n = min(map(len, xs)); k = min(map(len, fs))
            if not (out / (song + '-mix.wav')).exists(): y = sum(x[:n] for x in xs); sf.write(out / (song + '-mix.wav'), .7 * y / abs(y).max(), sr)
            yield dict(set='choir', name=song + '-mix', group='four singers', wav=out / (song + '-mix.wav'), f0=[g[:k] for g in fs], held=held)


def bass(a):
    import mido
    out = Path(a.work, 'filobass'); out.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(sorted(Path(a.sets, 'filobass', 'midi_fully_aligned').glob('*.mid'))):
        w = [q for q in Path(a.sets, 'filobass', 'audio_bass_stems').iterdir() if re.sub(r'\W', '', q.stem).lower() == re.sub(r'\W', '', f.stem).lower()]
        if not w: print('no audio', f.name); continue
        t, on, notes = 0, {}, []
        for m in mido.MidiFile(f):
            t += m.time
            if m.type in ('note_on', 'note_off'):
                if m.note in on: notes.append((on.pop(m.note) - 60, t - 60, m.note))
                if m.type == 'note_on' and m.velocity: on[m.note] = t
        c = out / (re.sub(r'\W', '', f.stem) + '.wav')
        if not c.exists(): subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', '60', '-t', str(CUT), '-i', w[0], '-ac', '1', c], check=True) if a.ffmpeg else sf.write(c, *(lambda x, sr: (x[60 * sr:(60 + CUT) * sr].mean(1), sr))(*sf.read(w[0], always_2d=True)))
        n = np.array([q for q in notes if 0 <= q[0] < CUT - .5]).reshape(-1, 3); yield dict(set='filobass', name=c.stem, group='jazz bass', wav=c, notes=n, held=i % 3 == 0, tol=.05)


def moments(a, t):
    """every 20 ms: the singers' pitches against those of the notes sounding"""
    detect(a, t); d = json.load(open(Path(a.work, 'notes-' + a.tag, t['set'] + '-' + t['name'] + '.json'))); h = d['hop'] / d['sampleRate']; n = len(t['f0'][0]); there = [[] for _ in range(n)]
    for q in d['notes']:
        if not (q['active'] and q['f0']): continue
        for i in range(max(0, int(np.ceil(q['start'] * h / .02))), min(n, int((q['end'] + 1) * h / .02) + 1)):
            k = min(len(q['f0']) - 1, max(0, round(i * .02 / h) - q['start'])); there[i].append(float(midi(q['f0'][k])) if q['f0'][k] > 0 else -99)
    c = collections.Counter()
    for i in range(n):
        ref = [float(midi(g[i])) for g in t['f0'] if g[i] > 0]; e = list(there[i]); c['played'] += len(ref); c['reported'] += len(e)
        for r in sorted(ref):
            if e and min(abs(x - r) for x in e) < .5: e.remove(min(e, key=lambda x: abs(x - r))); c['right'] += 1
            elif e and min(abs(x - r) for x in e) < 1.5: c['near'] += 1
        for x in e: v = [abs(x - r) for r in ref]; c['extra: ' + ('nobody sings' if not v else 'up to 1.5 st off' if min(v) < 1.5 else 'octave or twelfth' if any(abs(y - o) < .7 for y in v for o in (12, 19, 24)) else 'else')] += 1
    c['found anywhere'] = c['right'] + c['near']; return c


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for v in ('sets', 'work', 'cli', 'model', 'tag'): p.add_argument('--' + v, required=True)
    p.add_argument('--compare'); p.add_argument('--held', action='store_true'); p.add_argument('--ffmpeg', action='store_true'); p.add_argument('--cli-args', default=''); p.add_argument('--jobs', type=int, default=20)
    a = p.parse_args(); takes = [t for t in [*choir(a), *bass(a)] if a.held or not t['held']]; sums = collections.defaultdict(collections.Counter)
    with ThreadPoolExecutor(a.jobs) as pool: res = list(pool.map(lambda t: moments(a, t) if 'f0' in t else score(t, detect(a, t)), takes))
    for t, c in zip(takes, res): sums[('held ' if t['held'] else '') + t['group']].update(c)
    old = json.load(open(Path(a.work, 'voices-' + a.compare + '.json'))) if a.compare else {}; out = {}
    print(f"{'':28s} played  found  right     F1   any start / 1.5 st | of those reported, extra")
    for g, c in sorted(sums.items()):
        P, R, F = c['right'] / max(1, c['reported']), c['right'] / c['played'], 2 * c['right'] / (c['played'] + c['reported']); out[g] = F
        print(f"{g:28s} {c['played']:6d}  {100 * R:5.1f}  {100 * P:5.1f}  {100 * F:5.1f}" + (f" ({100 * (F - old[g]):+.1f})" if g in old else '') + f"   {100 * c['found anywhere'] / c['played']:5.1f} | " + '; '.join(f'{k[7:]} {100 * v / max(1, c["reported"]):.1f}' for k, v in c.most_common() if k.startswith('extra')))
    json.dump(out, open(Path(a.work, 'voices-' + a.tag + '.json'), 'w'))
