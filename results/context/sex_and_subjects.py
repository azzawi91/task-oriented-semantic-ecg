"""Two checks computed from the released predictions, without retraining.

Usage (in the unpacked data release, next to pred_cv.npz, pred_edb.npz, fastboot.py and confirmatory/):
  python sex_and_subjects.py sex        encoder context, code size and rhythm bytes in women and men (cross-validation)
  python sex_and_subjects.py subjects   European ST-T intervals with the subject list published by PhysioNet

patient_sex.csv holds the sex given in the PhysioNet record headers and the published subject of each record."""
import csv, json, sys, numpy as np, fastboot as FB
def load(f):
    d = np.load(f); P = {}
    for k in d.files:
        if "__" in k: c, u = k.split("__"); P.setdefault(c, {})[int(u)] = d[k]
    return d, P
rows = list(csv.DictReader(open("patient_sex.csv"))); out = {}
def show(name, A, B, y, cl):
    r = FB.boot(A, B, y, cl, "macro", 1000); out[name] = [r["diff"]] + r["ci95"]; print("%-34s %+.3f [%+.3f, %+.3f]" % (name, *out[name]), flush=True)
if sys.argv[1] == "sex":
    d, P = load("pred_cv.npz"); sx = {r["patient"]: r["sex"] for r in rows}; s = np.array([sx.get(p, "") for p in d["patient"]])
    for g in "FM":
        m = s == g; y = d["y"][m]; cl = d["patient"][m]; Q = {c: {u: v[m] for u, v in P[c].items()} for c in ("L4", "L32", "T4", "T32", "H", "Hn", "THn")}
        print(g, len(set(cl)), "patients", int(m.sum()), "windows")
        for a, b in (("T4", "L4"), ("T32", "T4"), ("Hn", "T4"), ("H", "T4"), ("THn", "T4"), ("Hn", "L4")): show("%s %s-%s" % (g, a, b), Q[a], Q[b], y, cl)
else:
    d, P = load("pred_edb.npz"); mp = {r["record"]: r["published_subject"] for r in rows}; cl = np.array([mp[r] for r in d["record"]]); y = d["y"]
    print(len(set(cl)), "subjects")
    c = np.load("confirmatory/confirm_pred_edb.npz"); assert (c["y"] == y).all()
    K = {n: {int(k.split("_")[1]): c[k] for k in c.files if k.startswith(n + "_")} for n in ("h", "l4", "l32", "rr")}
    for b in ("l32", "l4", "rr"): show("confirmatory hybrid - " + b, K["h"], K[b], y, cl)
    for a, b in (("T4", "L4"), ("H", "T4"), ("Hn", "T4"), ("THn", "T4")): show("%s-%s" % (a, b), P[a], P[b], y, cl)
json.dump(out, open("recomputed_%s.json" % sys.argv[1], "w"), indent=1)
