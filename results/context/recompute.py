"""Recompute every AUROC and paired difference of the encoder-context analysis from the released predictions alone.

Usage:  python recompute.py cv|ds2|svdb|incart|edb [--check]

pred_<eval>.npz holds, for the test windows of one evaluation:
  y        AAMI label per window (0 normal, 1 supraventricular ectopy, 2 ventricular ectopy)
  patient  patient (subject) identifier per window: the resampling unit of the bootstrap
  record   record identifier per window
  idx      window index in the pooled cache built by build_caches.py (not needed here)
  <code>__<run>   class probabilities (windows x 3) of one code in one training run; for cross-validation a run is
                  one repetition with the five test folds concatenated
With --check the result is compared with final_<eval>.json and the largest absolute deviation is printed."""
import sys, json, numpy as np, fastboot as FB
PAIRS = [("H","RR22p"),("L4","RR22p"),("H","L4"),("T4","L4"),("T32","L32"),("T32","T4"),("L32","L4"),("H","L32"),("H","T32"),("H","T4"),
         ("Hn","T4"),("Hn","T32"),("TH","T4"),("THn","T4"),("THn","Hn"),("THn","T32"),("H","RR10p"),("Hn","RR10"),("Hn","H"),
         ("RR10","RR10p"),("RRloc","RR10"),("T4","RR20"),("H24","Hn"),("TH24","THn")]
def main(tag, check):
    d = np.load("pred_%s.npz" % tag, allow_pickle=False); y = d["y"]; cl = d["patient"]
    P = {}
    for k in d.files:
        if "__" in k: c, u = k.split("__"); P.setdefault(c, {})[int(u)] = d[k]
    res = {"n_windows": int(len(y)), "n_patients": int(len(set(cl))), "units": len(P["L4"]), "codes": {}, "pairs": {}}
    for c, runs in P.items():
        r = {}
        for kind in ("macro", "clsS", "clsV", "abn"):
            v = [np.nanmean([FB._auc_exact(f(Pm), g(y).astype(int)) for f, g in FB.scores(kind)]) for Pm in runs.values()]
            r[kind] = float(np.mean(v))
            if kind == "macro": r["sd"] = float(np.std(v))
        res["codes"][c] = r
    nb = 2000 if len(y) < 20000 else 1000
    for a, b in PAIRS:
        if a in P and b in P: res["pairs"]["%s-%s" % (a, b)] = {k: FB.boot(P[a], P[b], y, cl, k, nb) for k in ("macro", "clsS", "abn")}
    json.dump(res, open("recomputed_%s.json" % tag, "w"), indent=1)
    print("%s: %d windows, %d patients, %d runs" % (tag, res["n_windows"], res["n_patients"], res["units"]))
    for c, r in res["codes"].items(): print("  %-6s macro %.3f  SVEB %.3f  abnormal %.3f" % (c, r["macro"], r["clsS"], r["abn"]))
    for k, v in res["pairs"].items(): m = v["macro"]; print("  %-12s %+.3f [%+.3f, %+.3f]" % (k, m["diff"], m["ci95"][0], m["ci95"][1]))
    if check:
        ref = json.load(open("final_%s.json" % tag)); dev = 0.0
        for c in ref["codes"]:
            for k in ("macro", "clsS", "clsV", "abn"): dev = max(dev, abs(ref["codes"][c][k] - res["codes"][c][k]))
        for p in ref["pairs"]:
            for k in ref["pairs"][p]:
                dev = max(dev, abs(ref["pairs"][p][k]["diff"] - res["pairs"][p][k]["diff"]), *[abs(x - z) for x, z in zip(ref["pairs"][p][k]["ci95"], res["pairs"][p][k]["ci95"])])
        print("largest absolute deviation from final_%s.json: %.2e" % (tag, dev))
if __name__ == "__main__": main(sys.argv[1], "--check" in sys.argv)
