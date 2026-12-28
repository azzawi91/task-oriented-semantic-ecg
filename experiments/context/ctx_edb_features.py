import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ctx_common as C
src = open(os.path.join(C.HERE, "ctx_features.py")).read().split("N = len(X); F22")[0].replace("R = C.R; X, y, g = C.data(); fs = 125", "R = C.R; fs = 125"); exec(src)
E = np.load(C.EXP + "/caches/edb.npz", allow_pickle=True); XE = E["X"]; N = len(XE); G2 = np.zeros((N, 10), np.float32); L2 = np.zeros((N, 10), np.float32)
for i in range(N):
    p = detect2(XE[i, 0]); G2[i] = global10(p); L2[i] = local10(p)
np.savez(os.path.join(C.WORK, "feats_edb.npz"), G2=G2, L2=L2); print("edb feats done", N)
