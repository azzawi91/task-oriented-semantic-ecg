"""Atrial fibrillation on the MIT-BIH Atrial Fibrillation Database: encoders of the three-database models applied unchanged,
receiver fitted by patient-level five-fold cross-validation within the database."""
import sys, os, glob, json, numpy as np, wfdb, torch
from scipy.signal import resample
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ctx_common as C
sys.path.insert(0, C.EXP); import fastboot as FB
from rev_model import Decoder, quantize_ste
R = C.R; H = os.path.join(C.WORK, "afdb"); os.makedirs(H, exist_ok=True); root = os.path.join(C.EXP, "work", "data", "afdb", "1.0.0")  # download with: wfdb.dl_database("afdb", root)
if not os.path.exists(H + "/cache.npz"):
    X, A, G = [], [], []
    for r in sorted(os.path.basename(f)[:-4] for f in glob.glob(root + "/*.dat")):
        rec = wfdb.rdrecord(os.path.join(root, r)); ann = wfdb.rdann(os.path.join(root, r), "atr"); fs = rec.fs; sig = rec.p_signal[:, :2]
        st = np.asarray(ann.sample); nm = [a.strip().lstrip("(").rstrip("\x00").strip() for a in ann.aux_note]; spw = int(round(10.0 * fs))
        for w in range(sig.shape[0] // spw):
            a, b = w * spw, (w + 1) * spw; i = int(np.searchsorted(st, (a + b) // 2, side="right") - 1)
            if i < 0: continue
            ch = []
            for k in range(2):
                x = resample(np.nan_to_num(sig[a:b, k].astype(np.float64)), 1250); sd = x.std(); ch.append(((x - x.mean()) / sd if sd > 1e-6 else x - x.mean()).astype(np.float32))
            X.append(np.stack(ch, 0)); A.append(nm[i]); G.append(r)
        print(r, len(X), flush=True)
    np.savez_compressed(H + "/cache.npz", X=np.stack(X), rhythm=np.asarray(A), groups=np.asarray(G))
d = np.load(H + "/cache.npz"); X = d["X"]; rhy = d["rhythm"].astype(str); g = d["groups"].astype(str); af = np.isin(rhy, ["AFIB", "AFL"]).astype(int); N = len(X)
print(N, "windows", len(set(g)), "records", dict(zip(*[a.tolist() for a in np.unique(rhy, return_counts=True)])), flush=True)
if not os.path.exists(H + "/feats.npz"):
    src = open(os.path.join(C.HERE, "ctx_features.py")).read().split("N = len(X); F22")[0].replace("R = C.R; X, y, g = C.data(); fs = 125", "fs = 125"); exec(src)
    G2 = np.zeros((N, 10), np.float32)
    for i in range(N): G2[i] = global10(detect2(X[i, 0]))
    np.savez(H + "/feats.npz", G2=G2); print("feats done", flush=True)
G2 = np.load(H + "/feats.npz")["G2"]
Z = {}
for s in range(10):
    for k in ("base", "tcn"):
        for D in (4, 32):
            p = H + "/z_%s_%d_%d.npy" % (k, D, s)
            if not os.path.exists(p):
                ck = torch.load("%s/%s_D%d_ds2_s%d_f0_r0.pt" % (C.OUT, k, D, s), map_location="cpu"); enc = C.make(k, 2, D); enc.load_state_dict(ck["enc"]); enc.eval(); zs = []
                with torch.no_grad():
                    for i in range(0, N, 512): zs.append(quantize_ste(enc(torch.tensor(X[i:i + 512]))[3], 8, False).numpy())
                np.save(p, np.concatenate(zs)); print("z", k, D, s, flush=True)
            Z[(k, D, s)] = np.load(p)
recs = sorted(set(g)); rng = np.random.default_rng(20261228); perm = rng.permutation(len(recs)); fold_of = {recs[j]: i % 5 for i, j in enumerate(perm)}; f = np.array([fold_of[r] for r in g])
def q(a, b): sc = R.dim_scale(a); return R.quantize(a, 8, sc), R.quantize(b, 8, sc)
P = {}
for s in range(10):
    out = {c: np.zeros((N, 3), np.float32) for c in ("L4", "L32", "T4", "T32", "RR10", "Hn", "THn")}
    for k in range(5):
        tr = f != k; te = f == k; a, b = q(G2[tr], G2[te]); ytr = af[tr]
        F = {"L4": (Z[("base", 4, s)][tr], Z[("base", 4, s)][te]), "L32": (Z[("base", 32, s)][tr], Z[("base", 32, s)][te]), "T4": (Z[("tcn", 4, s)][tr], Z[("tcn", 4, s)][te]), "T32": (Z[("tcn", 32, s)][tr], Z[("tcn", 32, s)][te]), "RR10": (a, b)}
        F["Hn"] = (np.concatenate([F["L4"][0], a], 1), np.concatenate([F["L4"][1], b], 1)); F["THn"] = (np.concatenate([F["T4"][0], a], 1), np.concatenate([F["T4"][1], b], 1))
        for c, (u, v) in F.items(): out[c][te] = R.logreg_readout(u, ytr, v, seed=s)
    for c in out: P.setdefault(c, {})[s] = out[c]
    print("seed", s, flush=True)
res = {"n_windows": int(N), "n_af": int(af.sum()), "n_patients": len(recs), "n_af_patients": int(len(set(g[af == 1]))), "codes": {}, "pairs": {}}
for c in P: res["codes"][c] = float(np.mean([FB._auc_exact(1.0 - Pu[:, 0].astype(float), af) for Pu in P[c].values()]))
for a, b in (("T4", "L4"), ("T32", "T4"), ("L32", "L4"), ("Hn", "L4"), ("Hn", "T4"), ("THn", "T4"), ("Hn", "RR10"), ("THn", "RR10"), ("T4", "RR10"), ("THn", "Hn")):
    res["pairs"]["%s-%s" % (a, b)] = FB.boot(P[a], P[b], af, g, "abn", 1000)
np.savez_compressed(H + "/pred_afdb.npz", y=af, patient=g, record=g, **{"%s__%d" % (c, u): v for c, d_ in P.items() for u, v in d_.items()})
json.dump(res, open(H + "/final_afdb.json", "w"), indent=1); print(json.dumps(res["codes"])); print({k: (round(v["diff"], 3), [round(x, 3) for x in v["ci95"]]) for k, v in res["pairs"].items()})
