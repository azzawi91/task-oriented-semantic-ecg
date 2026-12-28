"""Revision experiments R1: rhythm-capable encoder and stronger RR comparators."""
import os, sys, json, time, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__)); EXP = os.path.dirname(HERE); WORK = os.environ.get("CTX_WORK", os.path.join(HERE, "work")); sys.path.insert(0, EXP); os.environ.setdefault("ECG_WORK", EXP + "/work")
import rev_splits as S, rev_np as R
from rev_model import Encoder, Decoder, task_loss, quantize_ste, count_params, SeparableConv1d
torch.set_num_threads(1)
OUT = os.path.join(WORK, "runs"); os.makedirs(OUT, exist_ok=True)
_c = None
def data():
    global _c
    if _c is None:
        d = np.load(EXP + "/caches/pool_all.npz", allow_pickle=True); _c = (d["X"], d["y"], d["groups"].astype(str))
    return _c

class DilBlock(nn.Module):
    def __init__(self, c, dil):
        super().__init__(); self.dw = nn.Conv1d(c, c, 5, 1, 2 * dil, dilation=dil, groups=c); self.pw = nn.Conv1d(c, c, 1); self.norm = nn.GroupNorm(4, c)
    def forward(self, x): return x + F.gelu(self.norm(self.pw(self.dw(x))))

class EncoderTCN(Encoder):
    """Light encoder followed by six dilated depthwise-separable residual blocks (dilations 1..32 at the 64-ms token rate,
    receptive field about 16 s) and mean+max pooling: every code coefficient can depend on the order and spacing of beats."""
    def __init__(self, in_ch, latent=32, n_classes=3, bits=8):
        super().__init__(in_ch, latent=latent, n_classes=n_classes, bits=bits, use_transformer=False)
        self.tcn = nn.Sequential(*[DilBlock(self.d, 2 ** i) for i in range(6)])
        self.proj_latent = nn.Linear(2 * self.d, latent); self.ee_head = nn.Linear(2 * self.d, n_classes)
    def features(self, x):
        h = self.tcn(self.convs(self.stem(x))); return torch.cat([h.mean(2), h.amax(2)], 1)

def make(kind, C, D):
    if kind == "base": return Encoder(C, use_transformer=False, latent=D)
    if kind == "tcn": return EncoderTCN(C, latent=D)
    if kind == "tfpe": return Encoder(C, use_transformer=True, n_layers=2, pos_enc=True, latent=D)
    raise ValueError(kind)

def macs(kind, T=1250, C=2, D=4):
    L = (T + 6 - 7) // 2 + 1; m = C * 16 * 7 * L; c = 16
    for co in (32, 48): L = (L + 4 - 5) // 2 + 1; m += c * 5 * L + c * co * L; c = co
    if kind == "tcn": m += 6 * (48 * 5 + 48 * 48) * L; m += 96 * D
    else: m += 48 * D
    return m

def split(name, seed, fold=0, rep=0):
    X, y, g = data()
    if name == "ds2x":  # DS2 with record 201 (same subject as DS2 record 202) removed from training and validation
        tr, va, te = split("ds2", seed); return tr[g[tr] != "201"], va[g[va] != "201"], te
    if name in ("ds2", "lodo_svdb", "lodo_incart"):
        tr, va, te = S.dechazal_split(y, g, seed)
        dbs = {"ds2": ["svdb", "incart"], "lodo_svdb": ["incart"], "lodo_incart": ["svdb"]}[name]
        ext = np.where(np.array([any(s.startswith(p + "_") for p in dbs) for s in g]))[0]; tr = np.concatenate([tr, ext])
        if name != "ds2": te = np.where(np.char.startswith(g, name.split("_")[1] + "_"))[0]
        return tr, va, te
    if name == "cv":
        pid = S.patient_ids(g); use = np.array([p is not None for p in pid]); r = np.random.default_rng(4242 + 1000 * rep); fold_of = {}
        for db in ("mit", "svdb", "incart"):
            ps = sorted(set(p for p in pid if p is not None and p.startswith(db + ":"))); r.shuffle(ps)
            for i, pp in enumerate(ps): fold_of[pp] = i % 5
        f = np.array([fold_of.get(p, -1) for p in pid]); te = np.where(use & (f == fold))[0]
        mit_tr = sorted(set(p for p in pid if p is not None and p.startswith("mit:") and fold_of[p] != fold))
        val_p = set(np.random.default_rng(seed).choice(mit_tr, 6, replace=False)); va = np.where(np.array([p in val_p for p in pid]))[0]
        tr = np.where(use & (f != fold) & np.array([(p is not None) and (p not in val_p) for p in pid]))[0]; return tr, va, te
    raise ValueError(name)

def run(kind, D, name, seed, fold=0, rep=0, epochs=6, log=print, need_pt=False):
    tag = "%s_D%d_%s_s%d_f%d_r%d" % (kind, D, name, seed, fold, rep); p = os.path.join(OUT, tag + ".npz")
    if os.path.exists(p) and (not need_pt or os.path.exists(p[:-4] + '.pt')): return p
    X, y, g = data(); tr, va, te = split(name, seed, fold, rep)
    torch.manual_seed(2000 + seed); np.random.seed(seed)
    enc = make(kind, X.shape[1], D); dec = Decoder(latent=D); opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=3e-3)
    from torch.utils.data import DataLoader, TensorDataset
    loader = DataLoader(TensorDataset(torch.tensor(X[tr]), torch.tensor(y[tr])), batch_size=64, shuffle=True); t0 = time.time()   # identical to rev_train.train_one
    for ep in range(epochs):
        enc.train(); dec.train()
        for xb, yb in loader:
            zq, ee, rate, _ = enc(xb); loss, _ = task_loss(dec(zq), ee, zq, rate, yb)
            opt.zero_grad(); loss.backward(); opt.step()
    enc.eval(); dec.eval()
    def lat(idx):
        o = []
        with torch.no_grad():
            for i in range(0, len(idx), 512): o.append(quantize_ste(enc(torch.tensor(X[idx[i:i + 512]]))[3], 8, False).numpy())
        return np.concatenate(o).astype(np.float32)
    Ztr, Zte = lat(tr), lat(te)
    with torch.no_grad(): P = dec(torch.tensor(Zte)).softmax(-1).numpy().astype(np.float32)
    np.savez_compressed(p, Z_tr=Ztr, Z_te=Zte, P_te=P, idx_tr=tr, idx_te=te, params=count_params(enc), secs=time.time() - t0)
    torch.save({"enc": enc.state_dict(), "dec": dec.state_dict(), "kind": kind, "D": D}, p[:-4] + ".pt")
    log("%s done %.0fs params %d" % (tag, time.time() - t0, count_params(enc))); return p
