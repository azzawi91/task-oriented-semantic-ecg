import sys, os, numpy as np, wfdb; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ctx_common as C
import importlib.util
sp = importlib.util.spec_from_file_location("feats_mod", os.path.join(C.HERE, "ctx_features.py"))
src = open(os.path.join(C.HERE, "ctx_features.py")).read().split("N = len(X); F22")[0]; exec(src)
sys.path.insert(0, C.EXP); from rev_data import BEAT_SYMBOLS
d = np.load(C.EXP + "/caches/mitbih_fs125_both.npz", allow_pickle=True); Xm, gm, w = d["X"], d["groups"].astype(str), d["win_idx"]
root = C.EXP + "/work/data/mitdb/1.0.0"; ann = {}; tol = int(0.15 * 125)
st = {k: [0, 0, 0] for k in ("old", "new")}   # TP, FN, FP
for i in range(len(gm)):
    r = gm[i]
    if r not in ann:
        a = wfdb.rdann(os.path.join(root, r), "atr"); s = np.asarray(a.sample); k = np.array([c in BEAT_SYMBOLS for c in a.symbol]); ann[r] = s[k]
    s = ann[r]; a0 = w[i] * 3600; ref = (s[(s >= a0) & (s < a0 + 3600)] - a0) * 125.0 / 360.0
    ref = ref[(ref > tol) & (ref < 1250 - tol)]
    for k, det in (("old", R.detect_r_peaks(Xm[i, 0], 125)), ("new", detect2(Xm[i, 0]))):
        det = det[(det > tol) & (det < 1250 - tol)]; used = np.zeros(len(det), bool); tp = 0
        for t in ref:
            if len(det) == 0: break
            j = np.argmin(np.abs(det - t))
            if abs(det[j] - t) <= tol and not used[j]: used[j] = True; tp += 1
        st[k][0] += tp; st[k][1] += len(ref) - tp; st[k][2] += len(det) - tp
for k, (tp, fn, fp) in st.items(): print(k, "sensitivity %.4f  PPV %.4f  (beats %d)" % (tp / (tp + fn), tp / (tp + fp), tp + fn))
