# Encoder-context experiment

Code for the comparison of a short-context encoder (receptive field 0.25 s) with a long-context encoder (receptive
field about 16 s), each with and without ten RR-interval bytes, and for the two QRS detectors.

Run the main pipeline first (`bash run_all.sh` in `experiments/`), which downloads the databases and builds the
window caches. Then, from `experiments/context/`:

```bash
python ctx_features.py                 # RR codes of both detectors for the three development databases
python ctx_edb_features.py             # the same for the European ST-T Database
python ctx_detector_validation.py      # sensitivity and positive predictivity of both detectors (MIT-BIH annotations)
python ctx_train.py 0 & python ctx_train.py 1 ; wait
for e in ds2 cv svdb incart edb ds2x; do python ctx_analyze.py $e; done
python ctx_af.py                       # atrial fibrillation decided at the receiver from the cross-validation codes
```

Outputs are written to `experiments/context/work/` (set `CTX_WORK` to change it): `runs/` holds the codes of every
training run, `pred_<eval>.npz` the class probabilities of every code with window labels, patient and record
identifiers, and `final_<eval>.json` every AUROC and paired difference with its bootstrap interval.

| File | Contents |
|---|---|
| `ctx_common.py` | long-context encoder, data partitions, training loop (identical to the main pipeline) |
| `ctx_features.py` | fixed-threshold and adaptive-threshold QRS detectors, RR10 and beat-local RR codes |
| `ctx_train.py` | all training runs |
| `ctx_control.py` | control with the depth and pooling of the long-context encoder and a 0.25 s receptive field |
| `ctx_analyze.py` | receiver-side logistic regression for every code, paired two-level bootstrap |
| `ctx_af.py` | receiver refitted for atrial fibrillation or flutter on the MIT-BIH Arrhythmia patients |

`results/context/` in the repository root holds the released `pred_*.npz` and `final_*.json` files together with
`recompute.py`, which reproduces every number of the experiment from the predictions alone.
