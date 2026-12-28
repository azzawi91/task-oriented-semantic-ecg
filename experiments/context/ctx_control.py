"""Capacity and pooling control of the encoder-context experiment.

The long-context encoder differs from the short-context encoder in its receptive field, but also in depth, parameter
count and pooling (mean and maximum). This control keeps everything of the long-context encoder except the receptive
field: the same stem, the same two blocks, the same six residual blocks with their normalisation and activations, the
same mean and maximum pooling and the same linear layer, with the depthwise kernel of the six residual blocks set to 1
instead of 5. Its receptive field is therefore that of the short-context encoder (31 samples, 0.25 s).

Fixed before the first run: 4-byte code; ten repetitions of the patient-level cross-validation with the partitions and
seeds of the main experiment; loss, optimiser, schedule as for the other encoders; comparisons LC 4 B - control and
control - SC 4 B in three-class AUROC with the paired two-level bootstrap (1000 replicates).

Usage:  python ctx_control.py train <worker 0|1>      then      python ctx_control.py analyze"""
import sys, os, json, time, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ctx_common as C
import torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, C.EXP); import fastboot as FB
class PointBlock(nn.Module):
    def __init__(self, c):
        super().__init__(); self.dw = nn.Conv1d(c, c, 1, groups=c); self.pw = nn.Conv1d(c, c, 1); self.norm = nn.GroupNorm(4, c)
    def forward(self, x): return x + F.gelu(self.norm(self.pw(self.dw(x))))
class EncoderControl(C.EncoderTCN):
    def __init__(self, in_ch, latent=4):
        super().__init__(in_ch, latent=latent); self.tcn = nn.Sequential(*[PointBlock(self.d) for _ in range(6)])
_make = C.make
C.make = lambda kind, ch, D: EncoderControl(ch, latent=D) if kind == "ctl" else _make(kind, ch, D)
if __name__ == "__main__":
    if sys.argv[1] == "train":
        w = int(sys.argv[2])
        for r in range(10):
            for f in range(5):
                if (5 * r + f) % 2 == w: C.run("ctl", 4, "cv", r, f, r, log=lambda m: print(m, flush=True))
        print("WORKER DONE", flush=True)
    else:
        z = np.load(sys.argv[2] if len(sys.argv) > 2 else os.path.join(C.WORK, "pred_cv.npz"), allow_pickle=True); idx = z["idx"]; P = {}
        for r in range(10):
            parts = [np.load("%s/ctl_D4_cv_s%d_f%d_r%d.npz" % (C.OUT, r, f, r)) for f in range(5)]
            i = np.concatenate([p["idx_te"] for p in parts]); o = np.argsort(i, kind="stable"); assert np.array_equal(i[o], idx)
            P[r] = np.concatenate([p["P_te"] for p in parts])[o]
        A = {"LC4": {r: z["T4__%d" % r] for r in range(10)}, "SC4": {r: z["L4__%d" % r] for r in range(10)}, "CTL4": P}; yy = z["y"]; cl = z["patient"]
        res = {"codes": {c: {k: float(np.mean([np.nanmean([FB._auc_exact(f(Pu), gf(yy).astype(int)) for f, gf in FB.scores(k)]) for Pu in A[c].values()])) for k in ("macro", "clsS", "clsV", "abn")} for c in A}, "pairs": {}}
        for a, b in (("LC4", "CTL4"), ("CTL4", "SC4"), ("LC4", "SC4")):
            res["pairs"]["%s-%s" % (a, b)] = {k: FB.boot(A[a], A[b], yy, cl, k, 1000) for k in ("macro", "clsS")}
        np.savez_compressed(os.path.join(C.WORK, "pred_cv_control.npz"), idx=idx, y=yy, patient=cl, **{"CTL4__%d" % r: P[r] for r in P})
        json.dump(res, open(os.path.join(C.WORK, "final_control.json"), "w"), indent=1); print(json.dumps(res, indent=1))
