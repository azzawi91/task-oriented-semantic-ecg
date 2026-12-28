import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ctx_common as C
from scipy.signal import butter, filtfilt, find_peaks
R = C.R; X, y, g = C.data(); fs = 125
def detect2(x):
    b, a = butter(2, [5 / (fs / 2), 15 / (fs / 2)], btype="band"); f = filtfilt(b, a, x); s = np.diff(f, prepend=f[0]) ** 2
    w = int(0.15 * fs); m = np.convolve(s, np.ones(w) / w, mode="same"); pk, _ = find_peaks(m, distance=int(0.25 * fs))
    if len(pk) == 0: return np.zeros(0, int)
    h = m[pk]; spki = 0.5 * h[pk < 2 * fs].max() if (pk < 2 * fs).any() else 0.5 * h.max(); npki = 0.1 * np.median(h); out = []; rrm = None
    for i, (p, v) in enumerate(zip(pk, h)):
        thr = npki + 0.25 * (spki - npki)
        if v > thr:
            if out and rrm and p - out[-1] > 1.66 * rrm:              # search back for a missed beat
                c = [(vv, pp) for pp, vv in zip(pk[:i], h[:i]) if out[-1] + int(0.3 * fs) < pp < p - int(0.3 * fs) and vv > 0.5 * thr]
                if c: vv, pp = max(c); out.append(pp); spki = 0.25 * vv + 0.75 * spki
            out.append(p); spki = 0.125 * v + 0.875 * spki
            if len(out) > 2: rrm = np.mean(np.diff(out[-9:]))
        else: npki = 0.125 * v + 0.875 * npki
    return np.asarray(out, int)
def global10(p):
    if len(p) < 3: return np.zeros(10, np.float32)
    rr = np.diff(p) / fs; d = np.diff(rr)
    return np.array([rr.mean(), rr.std(), np.sqrt((d ** 2).mean()), (np.abs(d) > 0.05).mean(), rr.min(), rr.max(), rr.max() - rr.min(), rr.std() / max(rr.mean(), 1e-6), np.median(np.abs(rr - np.median(rr))), len(p) / 10.0], np.float32)
def local10(p):
    """Beat-local timing descriptors in the spirit of pre/post RR features, reduced to window statistics."""
    if len(p) < 4: return np.zeros(10, np.float32)
    rr = np.diff(p) / fs; med = np.median(rr); n = len(rr); ratio = rr[1:] / np.maximum(rr[:-1], 1e-3)
    loc = np.array([np.median(rr[max(0, i - 4):i]) if i > 0 else med for i in range(n)]); prem = rr < 0.85 * loc
    nxt = np.append(rr[1:], med); comp = prem & (nxt > 1.10 * med); noncomp = prem & ~comp
    d = np.diff(rr)
    return np.array([med, rr.min() / med, rr.max() / med, ratio.min(), ratio.max(), prem.mean(), comp.mean(), noncomp.mean(), np.sqrt((d ** 2).mean()) / med, n], np.float32)
N = len(X); F22 = R.rr_features(X, fs); G2 = np.zeros((N, 10), np.float32); L2 = np.zeros((N, 10), np.float32); L1 = np.zeros((N, 10), np.float32); nb = np.zeros((N, 2), int)
for i in range(N):
    p1 = R.detect_r_peaks(X[i, 0], fs); p2 = detect2(X[i, 0]); nb[i] = len(p1), len(p2)
    G2[i] = global10(p2); L2[i] = local10(p2); L1[i] = local10(p1)
np.savez(os.path.join(C.WORK, "feats.npz"), F22=F22, G2=G2, L2=L2, L1=L1, nb=nb)
print("done", F22.shape, nb.mean(0))
