"""Recompute the atrial-fibrillation analysis from the released predictions.

Usage:  python recompute_af.py

pred_af.npz: y = 1 for windows in atrial fibrillation or flutter (MIT-BIH Arrhythmia Database, non-paced patients),
patient, record, idx as in the other files; <code>__<repetition> holds the receiver output (column 0: probability of
no atrial fibrillation). Encoders are those of the three-class cross-validation; only the receiver was refitted."""
import json, numpy as np, fastboot as FB
d = np.load("pred_af.npz", allow_pickle=False); y = d["y"]; cl = d["patient"]; P = {}
for k in d.files:
    if "__" in k: c, u = k.split("__"); P.setdefault(c, {})[int(u)] = d[k]
ref = json.load(open("final_af.json")); dev = 0.0
print("%d windows, %d patients; %d windows of %d patients in atrial fibrillation or flutter" % (len(y), len(set(cl)), y.sum(), len(set(cl[y == 1]))))
for c in P:
    v = float(np.mean([FB._auc_exact(1.0 - Pu[:, 0].astype(float), y) for Pu in P[c].values()])); dev = max(dev, abs(v - ref["codes"][c])); print("  %-5s AUROC %.3f" % (c, v))
for k, r in ref["pairs"].items():
    a, b = k.split("-"); v = FB.boot(P[a], P[b], y, cl, "abn", 2000); dev = max(dev, abs(v["diff"] - r["diff"]), abs(v["ci95"][0] - r["ci95"][0]), abs(v["ci95"][1] - r["ci95"][1]))
    print("  %-10s %+.3f [%+.3f, %+.3f]" % (k, v["diff"], v["ci95"][0], v["ci95"][1]))
print("largest absolute deviation from final_af.json: %.2e" % dev)
