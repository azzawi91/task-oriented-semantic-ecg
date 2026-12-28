"""Recompute the pre-specified confirmatory comparison on the European ST-T Database from the released predictions.

Usage:  python recompute_confirmatory.py

confirmatory/confirm_pred_edb.npz holds the window labels (y), the subject of each window (subjects) and, for each of
the ten models fixed in the analysis plan, the class probabilities of the 14-byte hybrid code (h_<seed>), the 4-byte
and 32-byte learned codes (l4_<seed>, l32_<seed>) and the 22-byte RR-interval code (rr_<seed>)."""
import numpy as np, fastboot as FB
d = np.load("confirmatory/confirm_pred_edb.npz", allow_pickle=False); y = d["y"]; cl = d["subjects"].astype(str)
P = {c: {int(k.split("_")[1]): d[k] for k in d.files if k.startswith(c + "_")} for c in ("h", "l4", "l32", "rr")}
print("%d windows, %d subjects, %d models" % (len(y), len(set(cl)), len(P["h"])))
for name, b in (("hybrid 14 B - learned 32 B (primary)", "l32"), ("hybrid 14 B - learned 4 B", "l4"), ("hybrid 14 B - RR intervals 22 B", "rr")):
    for kind in ("macro", "abn"):
        r = FB.boot(P["h"], P[b], y, cl, kind, 1000)
        print("%-40s %-5s %.3f vs %.3f  %+.3f [%+.3f, %+.3f]" % (name, kind, r["a"], r["b"], r["diff"], r["ci95"][0], r["ci95"][1]))
