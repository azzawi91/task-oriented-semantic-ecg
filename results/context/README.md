# Predictions and statistics of the encoder-context experiment

Everything needed to recompute the reported AUROC values and paired differences without retraining a model.

| File | Contents |
|---|---|
| `pred_cv.npz` | patient-level five-fold cross-validation, 153 patients, 35,449 windows, ten repetitions |
| `pred_ds2.npz` | DS2 of the MIT-BIH Arrhythmia Database, 22 patients, ten seeds |
| `pred_svdb.npz` | MIT-BIH Supraventricular Arrhythmia Database held out of training, 78 patients, ten seeds |
| `pred_incart.npz` | St Petersburg INCART database held out of training, 32 patients, ten seeds |
| `pred_edb.npz` | European ST-T Database, 79 subjects, ten models (exploratory analysis) |
| `pred_ds2x.npz` | DS2 with record 201 (same subject as DS2 record 202) removed from training, ten seeds |
| `pred_af.npz`, `final_af.json`, `recompute_af.py` | atrial fibrillation or flutter against all other windows of the MIT-BIH Arrhythmia Database (43 non-paced patients), receiver refitted on the cross-validation codes, ten repetitions |
| `final_<eval>.json` | every AUROC and paired difference with its bootstrap interval, as reported |
| `recompute.py`, `fastboot.py` | recompute `final_<eval>.json` from `pred_<eval>.npz` |
| `confirmatory/confirm_pred_edb.npz`, `recompute_confirmatory.py` | predictions of the pre-specified confirmatory test, with labels and subjects, and its recomputation |
| `window_index.csv` | record, patient and label of every window index of the pooled cache (for the index-based files of earlier releases) |

## Arrays in `pred_<eval>.npz`

- `y`: AAMI window label (0 normal, 1 supraventricular ectopy, 2 ventricular ectopy)
- `patient`: patient or subject identifier of each window; the resampling unit of the bootstrap
- `record`: record identifier of each window
- `idx`: window index in the pooled cache; for the European ST-T file it indexes that database's own cache
- `<code>__<run>`: class probabilities (windows x 3) of one code in one training run

| Code | Meaning | Bytes |
|---|---|---|
| `L4`, `L32` | short-context encoder (receptive field 0.25 s) | 4, 32 |
| `T4`, `T32` | long-context encoder (receptive field about 16 s) | 4, 32 |
| `RR10p`, `RR22p` | RR-interval codes, fixed-threshold detector | 10, 22 |
| `RR10`, `RRloc`, `RR20` | RR10, beat-local RR code, and both, adaptive detector | 10, 10, 20 |
| `H` | `L4` + `RR10p`: the hybrid code of the pre-specified analyses | 14 |
| `Hn`, `H24` | `L4` + `RR10`, `L4` + `RR20` (adaptive detector) | 14, 24 |
| `TH`, `THn`, `TH24` | `T4` + `RR10p`, `T4` + `RR10`, `T4` + `RR20` | 14, 14, 24 |

## Use

```bash
pip install numpy
python recompute.py cv --check        # also: ds2, svdb, incart, edb, ds2x
python recompute_af.py
python recompute_confirmatory.py
```

`--check` prints the largest absolute deviation from `final_<eval>.json`; it is zero. Point estimates are exact
rank-based AUROC values. Intervals come from a paired two-level bootstrap over patients and training runs with a
fixed random seed. For the confirmatory test this fast bootstrap gives interval ends within 0.005 of those of the
original analysis script (`new_confirm2.py`), whose values are the ones reported.

## Control for depth and pooling

`pred_cv_control.npz` holds the class probabilities of the control encoder (`CTL4__<run>`, ten cross-validation
repetitions) with the same windows and patients as `pred_cv.npz`, and `final_control.json` every value of Supplementary
Table S18. To recompute it from the predictions, train with `experiments/context/ctx_control.py train 0` and `train 1`
and run `python ctx_control.py analyze <path to pred_cv.npz>`.
