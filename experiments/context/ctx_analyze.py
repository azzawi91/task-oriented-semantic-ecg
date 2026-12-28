"""Final analysis for the revision: predictions per evaluation set, AUROC table, paired bootstrap differences, LaTeX macros."""
import sys, os, json, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ctx_common as C
sys.path.insert(0, C.EXP); import fastboot as FB
import torch
from rev_model import Decoder, quantize_ste
R = C.R; X, y, g = C.data(); pid = np.array([p if p is not None else "x" for p in C.S.patient_ids(g)])
Fz = np.load(os.path.join(C.WORK, "feats.npz")); F22, G2, L2 = Fz["F22"], Fz["G2"], Fz["L2"]
FE = {"RR10p": F22[:, :10], "RR10": G2, "RRloc": L2, "RR20": np.concatenate([G2, L2], 1), "RR22p": F22}
def q(Ftr, Fte):
    sc = R.dim_scale(Ftr); return R.quantize(Ftr, 8, sc), R.quantize(Fte, 8, sc)
def unit_preds(parts, name, edb=None):
    acc = {}; ii = []
    for (s, f, r) in parts:
        z = {(k, D): np.load("%s/%s_D%d_%s_s%d_f%d_r%d.npz" % (C.OUT, k, D, name, s, f, r)) for k in ("base", "tcn") for D in (4, 32)}
        tr = z[("base", 4)]["idx_tr"]; ytr = y[tr]
        if edb is None:
            te = z[("base", 4)]["idx_te"]; ii.append(te); Zte = {kd: zz["Z_te"] for kd, zz in z.items()}; Pte = {kd: zz["P_te"] for kd, zz in z.items()}; Fte = {n: F[te] for n, F in FE.items()}
        else:
            XE, FEe = edb; Zte, Pte = {}, {}
            for (k, D) in z:
                ck = torch.load("%s/%s_D%d_%s_s%d_f%d_r%d.pt" % (C.OUT, k, D, name, s, f, r), map_location="cpu"); enc = C.make(k, 2, D); dec = Decoder(latent=D); enc.load_state_dict(ck["enc"]); dec.load_state_dict(ck["dec"]); enc.eval(); dec.eval(); zs, ps = [], []
                with torch.no_grad():
                    for i in range(0, len(XE), 512):
                        zq = quantize_ste(enc(torch.tensor(XE[i:i + 512]))[3], 8, False); zs.append(zq.numpy()); ps.append(dec(zq).softmax(-1).numpy())
                Zte[(k, D)] = np.concatenate(zs); Pte[(k, D)] = np.concatenate(ps)
            ii.append(np.arange(len(XE))); Fte = FEe
        def add(c, P): acc.setdefault(c, []).append(P.astype(np.float32))
        for (k, D), P in Pte.items(): add("%s%d" % ("L" if k == "base" else "T", D), P)
        fq = {n: q(FE[n][tr], Fte[n]) for n in FE}
        for n, (a, b) in fq.items(): add(n, R.logreg_readout(a, ytr, b, seed=s))
        for k, pre in (("base", ""), ("tcn", "T")):
            Zt, Ze = z[(k, 4)]["Z_tr"], Zte[(k, 4)]
            for n, lab in (("RR10p", "H"), ("RR10", "Hn"), ("RR20", "H24")):
                a, b = fq[n]; add(pre + lab, R.logreg_readout(np.concatenate([Zt, a], 1), ytr, np.concatenate([Ze, b], 1), seed=s))
    idx = np.concatenate(ii); o = np.argsort(idx, kind="stable")
    return {c: np.concatenate(v)[o] for c, v in acc.items()}, idx[o]
PAIRS = [("H", "RR22p"), ("L4", "RR22p"), ("H", "L4"), ("T4", "L4"), ("T32", "L32"), ("T32", "T4"), ("L32", "L4"), ("H", "L32"), ("H", "T32"), ("H", "T4"), ("Hn", "T4"), ("Hn", "T32"), ("TH", "T4"), ("THn", "T4"), ("THn", "Hn"), ("THn", "T32"),
         ("H", "RR10p"), ("Hn", "RR10"), ("Hn", "H"), ("RR10", "RR10p"), ("RRloc", "RR10"), ("T4", "RR20"), ("H24", "Hn"), ("TH24", "THn")]
def evaluate(tag, name, units, edb=None, ylab=None, clusters=None, recs=None):
    cache = os.path.join(C.WORK, "pred_%s.npz") % tag
    if os.path.exists(cache):
        zz = np.load(cache, allow_pickle=True); idx = zz["idx"]; P = {}
        for k in zz.files:
            if k in ("idx", "y", "patient", "record"): continue
            c, u = k.rsplit("__", 1); P.setdefault(c, {})[int(u)] = zz[k]
    else:
        P = {}; idx = None
        for u, parts in units.items():
            pu, idx = unit_preds(parts, name, edb)
            for c, v in pu.items(): P.setdefault(c, {})[u] = v
            print(tag, "unit", u, "done", flush=True)
        yy0 = y[idx] if ylab is None else ylab; cl0 = pid[idx] if clusters is None else clusters; rec0 = g[idx] if recs is None else recs
        np.savez_compressed(cache, idx=idx, y=yy0, patient=cl0, record=rec0, **{"%s__%d" % (c, u): v for c, d in P.items() for u, v in d.items()})
    yy = y[idx] if ylab is None else ylab; cl = pid[idx] if clusters is None else clusters; res = {"n_windows": int(len(yy)), "n_patients": int(len(set(cl))), "units": len(P["L4"]), "codes": {}, "pairs": {}}
    for c in P:
        res["codes"][c] = {k: float(np.mean([np.nanmean([FB._auc_exact(f(Pu), gf(yy).astype(int)) for f, gf in FB.scores(k)]) for Pu in P[c].values()])) for k in ("macro", "clsS", "clsV", "abn")}
        res["codes"][c]["sd"] = float(np.std([np.nanmean([FB._auc_exact(f(Pu), gf(yy).astype(int)) for f, gf in FB.scores("macro")]) for Pu in P[c].values()]))
    for a, b in PAIRS:
        res["pairs"]["%s-%s" % (a, b)] = {k: FB.boot(P[a], P[b], yy, cl, k, 2000 if len(yy) < 20000 else 1000) for k in ("macro", "clsS", "abn")}
    json.dump(res, open(os.path.join(C.WORK, "final_%s.json") % tag, "w"), indent=1); print(tag, "written", flush=True)
which = sys.argv[1]
def have(name, s, f, r, pt=False): return all(os.path.exists("%s/%s_D%d_%s_s%d_f%d_r%d.%s" % (C.OUT, k, D, name, s, f, r, "pt" if pt else "npz")) for k in ("base", "tcn") for D in (4, 32))
if which == "ds2": evaluate("ds2", "ds2", {s: [(s, 0, 0)] for s in range(10)})
if which == "cv": evaluate("cv", "cv", {r: [(r, f, r) for f in range(5)] for r in range(10) if all(have("cv", r, f, r) for f in range(5))})
if which == "svdb": evaluate("svdb", "lodo_svdb", {s: [(s, 0, 0)] for s in range(10) if have("lodo_svdb", s, 0, 0)})
if which == "incart": evaluate("incart", "lodo_incart", {s: [(s, 0, 0)] for s in range(10) if have("lodo_incart", s, 0, 0)})
if which == "edb":
    E = np.load(C.EXP + "/caches/edb.npz", allow_pickle=True); Fe = np.load(os.path.join(C.WORK, "feats_edb.npz"))
    FEe = {"RR10p": E["F"][:, :10], "RR10": Fe["G2"], "RRloc": Fe["L2"], "RR20": np.concatenate([Fe["G2"], Fe["L2"]], 1), "RR22p": E["F"]}
    evaluate("edb", "ds2", {s: [(s, 0, 0)] for s in range(10) if have("ds2", s, 0, 0, pt=True)}, edb=(E["X"], FEe), ylab=E["y"], clusters=E["subjects"].astype(str), recs=E["groups"].astype(str))
if which == "ds2x": evaluate("ds2x", "ds2x", {s: [(s, 0, 0)] for s in range(10) if have("ds2x", s, 0, 0)})
