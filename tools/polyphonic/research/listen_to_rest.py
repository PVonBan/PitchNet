"""Take the sure notes out of the recording and listen to the rest again: does the detector then hear notes it missed?
  python listen_to_rest.py --data D --cli CLI --model M --work W [--every 8]"""
import argparse, json, subprocess, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, mir_eval
import evaluate_guitarset as gs
ap = argparse.ArgumentParser()
for x in ('data', 'cli', 'model', 'work'): ap.add_argument('--' + x, required=True)
ap.add_argument('--every', type=int, default=8); a = ap.parse_args()
hz = lambda m: 440 * 2 ** ((np.asarray(m) - 69) / 12)
base = ['--detector', 'learned', '--model', a.model]
def notes(wav, j, *more):
    subprocess.run([a.cli, str(wav), *base, '--json', str(j), *more], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    d = json.load(open(j)); h = d['hop'] / d['sampleRate']
    return [(k, q['start'] * h, (q['end'] + 1) * h, 69 + 12 * np.log2(np.median(q['f0']) / 440), q['p']) for k, q in enumerate(d['notes']) if q['active'] and q['f0']]
def one(name):
    w = gs.audio(a.data, name, 'mic'); ref = np.array(gs.annotations(a.data, name)[0])[:, :3]
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); first = notes(w, t / 'a.json', '--notes-only')
        notes(w, t / 'b.json', '--out', str(t / 'rest.wav'), *[x for n in first for x in ('--edit', f'{n[0]}:0:0:mute')])
        rest = notes(t / 'rest.wav', t / 'c.json', '--notes-only')
    F = np.array([n[1:] for n in first]); k = mir_eval.transcription.match_notes(ref[:, :2], hz(ref[:, 2]), F[:, :2], hz(F[:, 2]), offset_ratio=None)
    left = ref[[i for i in range(len(ref)) if i not in {i for i, _ in k}]]
    new = np.array([n[1:] for n in rest if not any(abs(n[3] - m[2]) < .7 and m[0] - .1 < n[1] < m[1] for m in F)]).reshape(-1, 4)
    hit = {j for _, j in mir_eval.transcription.match_notes(left[:, :2], hz(left[:, 2]), new[:, :2], hz(new[:, 2]), offset_ratio=None)} if len(left) and len(new) else set()
    return len(ref), len(left), [(n[3], n[1] - n[0], j in hit) for j, n in enumerate(new)]
names = [n for n in gs.takes(a.data) if gs.split_of(n) == 'tune'][::a.every] + [n for n in gs.takes(a.data) if gs.split_of(n) == 'tune'][1::a.every]
with ThreadPoolExecutor(10) as pool: R = list(pool.map(one, names))
N, L = sum(r[0] for r in R), sum(r[1] for r in R); C = [c for r in R for c in r[2]]
print(f'{len(names)} takes, {N} notes, {L} missed at first; the rest gives {len(C)} more, {sum(c[2] for c in C)} of them real')
for bar in (.5, .6, .7, .8, .9, .95):
    c = [x for x in C if x[0] >= bar]; print(f'  certainty from {bar}: {len(c)} more notes, {sum(x[2] for x in c)} real')
