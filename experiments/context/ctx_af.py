"""Rhythm-level analysis: atrial fibrillation/flutter windows against all other windows of the MIT-BIH Arrhythmia Database,
decided at the receiver from the transmitted codes of the cross-validation runs (encoders unchanged, receiver refitted)."""
import sys, os, json, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ctx_common as C
sys.path.insert(0, C.EXP); import fastboot as FB
R = C.R; X, y, g = C.data(); pid = np.array([p if p is not None else "x" for p in C.S.patient_ids(g)])
m = np.load(C.EXP + "/caches/mitbih_fs125_both.npz", allow_pickle=True); NM = len(m["y"]); rhy = m["rhythm"].astype(str)
af = np.zeros(len(y), int); af[:NM] = np.isin(rhy, ["AFIB", "AFL"]).astype(int)
Fz = np.load(os.path.join(C.WORK, "feats.npz")); G2 = Fz["G2"]
def q(a, b): sc = R.dim_scale(a); return R.quantize(a, 8, sc), R.quantize(b, 8, sc)
P = {}; idx_all = None
for r in range(10):
    acc = {}; ii = []
    for f in range(5):
        z = {(k, D): np.load("%s/%s_D%d_cv_s%d_f%d_r%d.npz" % (C.OUT, k, D, r, f, r)) for k in ("base", "tcn") for D in (4, 32)}
        tr = z[("base", 4)]["idx_tr"]; te = z[("base", 4)]["idx_te"]; mt = tr < NM; me = te < NM; ii.append(te[me]); ytr = af[tr[mt]]
        a, b = q(G2[tr], G2[te]); a, b = a[mt], b[me]
        feats = {"L4": (z[("base", 4)]["Z_tr"][mt], z[("base", 4)]["Z_te"][me]), "L32": (z[("base", 32)]["Z_tr"][mt], z[("base", 32)]["Z_te"][me]),
                 "T4": (z[("tcn", 4)]["Z_tr"][mt], z[("tcn", 4)]["Z_te"][me]), "T32": (z[("tcn", 32)]["Z_tr"][mt], z[("tcn", 32)]["Z_te"][me]), "RR10": (a, b)}
        feats["Hn"] = (np.concatenate([feats["L4"][0], a], 1), np.concatenate([feats["L4"][1], b], 1)); feats["THn"] = (np.concatenate([feats["T4"][0], a], 1), np.concatenate([feats["T4"][1], b], 1))
        for c, (ftr, fte) in feats.items(): acc.setdefault(c, []).append(R.logreg_readout(ftr, ytr, fte, seed=r).astype(np.float32))
    idx = np.concatenate(ii); o = np.argsort(idx, kind="stable"); idx_all = idx[o]
    for c, v in acc.items(): P.setdefault(c, {})[r] = np.concatenate(v)[o]
    print("rep", r, flush=True)
yy = af[idx_all]; cl = pid[idx_all]; res = {"n_windows": int(len(yy)), "n_af": int(yy.sum()), "n_patients": int(len(set(cl))), "n_af_patients": int(len(set(cl[yy == 1]))), "label_of_af_windows": np.bincount(y[idx_all][yy == 1], minlength=3).tolist(), "codes": {}, "pairs": {}}
for c in P: res["codes"][c] = float(np.mean([FB._auc_exact(1.0 - Pu[:, 0].astype(float), yy) for Pu in P[c].values()]))
for a, b in (("T4", "L4"), ("T32", "T4"), ("L32", "L4"), ("Hn", "L4"), ("Hn", "T4"), ("THn", "T4"), ("Hn", "RR10"), ("T4", "RR10")):
    res["pairs"]["%s-%s" % (a, b)] = FB.boot(P[a], P[b], yy, cl, "abn", 2000)
np.savez_compressed(os.path.join(C.WORK, "pred_af.npz"), idx=idx_all, y=yy, patient=cl, record=g[idx_all], **{"%s__%d" % (c, u): v for c, d in P.items() for u, v in d.items()})
json.dump(res, open(os.path.join(C.WORK, "final_af.json"), "w"), indent=1); print(json.dumps(res["codes"])); print({k: (round(v["diff"], 3), [round(x, 3) for x in v["ci95"]]) for k, v in res["pairs"].items()})
