"""When a chord's reading should be marked as doubtful: what tells right from wrong ones (root and third) on GuitarSet's tuning takes, a player left out
at a time, and the rule's numbers on the takes held back.

  python chord_doubt.py --data GUITARSET --work WORK --tracker chord_track --suffix=-real1"""
import argparse, subprocess
from pathlib import Path
import numpy as np
import evaluate_guitarset as gs

p = argparse.ArgumentParser(); p.add_argument('--data', required=True); p.add_argument('--work', required=True); p.add_argument('--tracker', required=True)
p.add_argument('--suffix', default=''); a = p.parse_args()
tmp = Path(a.work, 'doubt'); tmp.mkdir(exist_ok=True)
comp = gs.takes(a.data, 'comp'); rows = []
info = {n: gs.annotations(a.data, n) for n in comp}
(tmp / 'jobs').write_text(''.join(f"{Path(a.work, 'notes-mic' + a.suffix, n + '.txt')} {tmp / n} {gs.grid(info[n][2])[0]:.9f} {gs.grid(info[n][2])[1]:.9f}\n" for n in comp))
subprocess.run([a.tracker, str(tmp / 'jobs')], check=True)
for n in comp:
    step = gs.grid(info[n][2])[0]
    ref = [(s, e, gs.parse(v)) for s, e, v in info[n][1][1]]
    for line in (tmp / n).read_text().splitlines():
        s, e, root, bass, tones, margin, fit = line.split()[:7]
        s, e, tones = float(s), float(e), frozenset(k for k in range(12) if int(tones) >> k & 1)
        good = time = 0
        for r in ref:
            d = min(e, r[1]) - max(s, r[0])
            if d > 0 and r[2] is not None:
                x = gs.same(r[2], (int(root), int(bass), tones)); time += d; good += d * (x[0] and x[1] is not False)
        if time > 0:
            rows.append((gs.split_of(n), n[:2], time, good / time, float(margin), float(fit), np.log2((e - s) / step), len(tones), float(3 not in tones and 4 not in tones)))
split, player = np.array([r[0] for r in rows]), np.array([r[1] for r in rows]); X = np.array([r[2:] for r in rows], float)
time, good, F = X[:, 0], X[:, 1], X[:, 2:]
names = ['margin', 'fit', 'log2 beats', 'tones', 'no third']


def logistic(F, y, w):
    m, s = F.mean(0), F.std(0) + 1e-9; Z = np.c_[(F - m) / s, np.ones(len(F))]; b = np.zeros(Z.shape[1])
    for _ in range(50):
        q = 1 / (1 + np.exp(-Z @ b)); H = (Z * (w * q * (1 - q))[:, None]).T @ Z + np.diag([1.] * (len(b) - 1) + [0]); b += np.linalg.solve(H, Z.T @ (w * (y - q)) - np.r_[b[:-1], 0])
    return np.r_[b[:-1] / s, b[-1] - (b[:-1] * m / s).sum()]


def report(label, score, use):
    order = np.argsort(score[use]); t, g = time[use][order], good[use][order]; c = np.cumsum(t) / t.sum(); out = []
    for share in (.05, .1, .15, .2, .25):
        k = c <= share; out.append(f'{100 * share:.0f} %: {100 * (1 - (t * g)[k].sum() / t[k].sum()):.0f} / {100 * (1 - (t * g)[~k].sum() / t[~k].sum()):.0f}')
    print(f'{label:34s} marked -> wrong among marked / among the rest, %:  ' + '   '.join(out))


tune = split == 'tune'
print('wrong on the whole, %: tune', round(100 * (1 - (time * good)[tune].sum() / time[tune].sum()), 1), 'held', round(100 * (1 - (time * good)[~tune].sum() / time[~tune].sum()), 1))
for cols in ([0], [0, 1], [0, 1, 2], [0, 1, 2, 3, 4]):
    s = np.zeros(len(F))
    for q in np.unique(player[tune]):
        b = logistic(F[tune & (player != q)][:, cols], good[tune & (player != q)], time[tune & (player != q)]); k = tune & (player == q); s[k] = F[k][:, cols] @ b[:-1] + b[-1]
    report('tune ' + '+'.join(names[c] for c in cols), s, tune)
    b = logistic(F[tune][:, cols], good[tune], time[tune]); s = F[:, cols] @ b[:-1] + b[-1]; report('held', s, ~tune); print('      weights', np.round(b, 3), 'score at 10/15/20 % of tune', np.round(np.quantile(np.repeat(s[tune], np.maximum(1, (time[tune] * 10).astype(int))), [.1, .15, .2]), 2))
