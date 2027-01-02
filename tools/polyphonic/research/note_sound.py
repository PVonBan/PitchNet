"""What one steady note sounds like, and one against another (moved_notes.py, moved_in_chord.py)."""
import numpy as np
SR = 44100
hz = lambda m: 440 * 2 ** ((m - 69) / 12)


def look(x, midi):
    """Partials' levels (dB), the sound between them, the attack, the trembling of the level; None where there is no steady note."""
    s = x[int(.25 * SR):int(1.05 * SR)]
    if len(s) < .5 * SR or np.sqrt(np.mean(s ** 2)) < 1e-5: return None
    n = 1 << 16; A = np.abs(np.fft.rfft(s * np.hanning(len(s)), n)) ** 2 / len(s); df = SR / n
    lo, hi = int(hz(midi - .6) / df), int(hz(midi + .6) / df); f0 = (lo + np.argmax(A[lo:hi])) * df; P, N = [], []
    if A[lo:hi].max() < 1e-4 * A.max():                                        # a fundamental too weak to read: from the second partial
        q = slice(int(1.94 * hz(midi) / df), int(2.06 * hz(midi) / df)); f0 = (q.start + np.argmax(A[q])) * df / 2
    for h in range(1, 16):
        if h * f0 > 11000: break
        w = .03 * f0 + .004 * h * f0; i, j = int((h * f0 - w) / df), int((h * f0 + w) / df) + 1; P.append(A[i:j].sum()); i, j = int((h + .38) * f0 / df), int((h + .62) * f0 / df) + 1; N.append(A[i:j].mean() * f0 / df)
    k = int(.005 * SR); e = np.sqrt(np.convolve(x ** 2, np.ones(k) / k, 'same'))[::k // 5]; top = np.percentile(e, 90); up = np.argmax(e > .1 * top), np.argmax(e > .8 * top); v = 20 * np.log10(e[int(.25 * SR / (k // 5)):int(1.05 * SR / (k // 5))] + 1e-9); t = np.arange(len(v)); v = v - np.polyval(np.polyfit(t, v, 2), t)
    return np.array(P), np.array(N), (up[1] - up[0]) * (k // 5) / SR * 1000, v.std(), 10 * np.log10(np.mean(s ** 2)), f0


def against(p, q):
    """p against the real one q: tone, bright, breath."""
    n = min(len(p[0]), len(q[0])); A, B = (10 * np.log10(v[0][:n] / v[0][:n].sum() + 1e-9) for v in (p, q)); w = np.clip((np.maximum(A, B) + 50) / 50, 0, 1); d = A - B; h = np.arange(1, n + 1)
    c = np.log2(h) - (np.log2(h) * w).sum() / w.sum(); bright = (d * c * w).sum() / max(1e-9, (c * c * w).sum()) * 2
    return (np.abs(d) * w).sum() / w.sum(), bright if n > 2 else 0, 10 * np.log10((p[1][:n].sum() / p[0][:n].sum() + 1e-9) / (q[1][:n].sum() / q[0][:n].sum() + 1e-9))
