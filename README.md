# Compact ECG codes are limited by rhythm, not size

**A compact ECG code must carry beat timing.** Code, results and figures for the manuscript "Compact Task-Oriented ECG Codes on Unseen Patients Are Limited by Rhythm, Not Size".

A wearable ECG patch normally sends the waveform, or a compressed version of it, and a computer at the other end decides whether the rhythm is abnormal. If the receiver only needs the *decision*, the patch can send a code of a few bytes instead. This project asks what limits such a code on patients and databases it has never seen: how many bytes it has, or what the bytes hold.

![Two ways to use a small byte budget](figures/article_figure1.png)

## Main results

The task is the three-class AAMI decision for each 10-second, two-lead window: normal, supraventricular ectopy, ventricular ectopy. Numbers are macro-averaged AUROC. Differences are paired, with bootstrap 95% intervals over test patients and training runs.

Two encoders are compared. The *short-context* encoder sees a quarter of a second at a time and cannot represent the interval between beats (3,163 parameters, 0.59 million operations per window). The *long-context* encoder has a receptive field of about 16 seconds (19,915 parameters, 2.99 million operations). "RR" is ten bytes of RR-interval statistics from an adaptive-threshold QRS detector.

| Evaluation | Short context, 4 B | Short context, 32 B | Long context, 4 B | Long context, 32 B | Short context + RR, 14 B | Long context + RR, 14 B |
|---|---|---|---|---|---|---|
| 10 x 5-fold cross-validation, 153 patients | 0.814 | 0.818 | 0.944 | 0.948 | 0.941 | **0.962** |
| DS2 of MIT-BIH Arrhythmia, 22 patients | 0.878 | 0.859 | 0.946 | 0.947 | 0.927 | **0.952** |
| MIT-BIH Supraventricular, held out of training, 78 patients | 0.772 | 0.763 | 0.894 | 0.899 | 0.910 | **0.923** |
| St Petersburg INCART, held out of training, 32 patients | 0.812 | 0.812 | 0.936 | 0.952 | 0.949 | **0.957** |
| European ST-T, 79 subjects (exploratory for the long-context encoder) | 0.711 | 0.703 | 0.926 | 0.932 | 0.907 | **0.941** |

![Encoder context and rhythm bytes](figures/article_figure2.png)

- **Code size does not matter.** In cross-validation, 32 bytes differ from 4 by +0.004 (-0.007 to +0.014) for the long-context encoder and by +0.004 (-0.010 to +0.017) for the short-context encoder.
- **Beat timing does.** At 4 bytes the long-context encoder exceeds the short-context encoder by +0.131 (+0.101 to +0.160) in cross-validation, +0.068 (+0.025 to +0.131) on DS2, and +0.122 (+0.088 to +0.158) and +0.125 (+0.075 to +0.181) on the held-out databases.
- **Ten RR bytes are a second, cheaper carrier of beat timing.** Appended to the short-context code, at one fifth of the computation, they give a 14-byte code that differs from the 4-byte long-context code by -0.003 (-0.013 to +0.007) in cross-validation with the adaptive detector and by -0.016 (-0.030 to -0.002) with the fixed-threshold detector.
- **The RR bytes still help an encoder that has the context.** Appended to the long-context code they add +0.017 (+0.010 to +0.025) in cross-validation and +0.028 (+0.016 to +0.043) and +0.021 (+0.003 to +0.047) on the held-out databases.
- **A second decision from the same bytes.** With only the receiver refitted, atrial fibrillation is identified at an AUROC of 0.896 from the 14-byte hybrid and 0.661 from the 4-byte long-context code (+0.235, +0.156 to +0.344; six of 43 patients in atrial fibrillation).
- **Confirmatory test.** The comparison of the 14-byte hybrid (short-context code plus RR bytes, fixed-threshold detector) with the 32-byte short-context code on the European ST-T Database was fixed in [`CONFIRMATION_PLAN.md`](CONFIRMATION_PLAN.md) before that database was downloaded, and was run once: +0.187 (+0.140 to +0.242).
- **Reconstruction coding:** a wavelet coder with a classifier retrained on its output is still 0.054 below the 4-byte short-context code at 64 bytes.

![Diagnostic rate-distortion curve](figures/article_figure4.png)

- **Women and men.** In the 75 cross-validation patients whose sex is published, temporal context is worth +0.113 (+0.054 to +0.166) in 34 women and +0.138 (+0.059 to +0.211) in 41 men, and 32 bytes differ from 4 by -0.007 (-0.030 to +0.018) and +0.006 (-0.008 to +0.021) (`results/context/sex_and_subjects.py`, exploratory).

### Scope of the results

- On the European ST-T Database, whose lead pairs differ from the training data, the pre-specified hybrid differs from the 22-byte RR-interval code by -0.017 (-0.058 to +0.016), and in the exploratory analysis from the 4-byte long-context code by -0.036 (-0.076 to +0.003).
- For the abnormal-versus-normal question on the held-out Supraventricular database, the RR-interval code alone is above the pre-specified hybrid (0.952 vs 0.907).
- With the number of training steps held equal, 171 training records instead of 18 give +0.066 (-0.021 to +0.147) on DS2.
- Letting windows of the test patients into training raises the AUROC by 0.061 (+0.002 to +0.102; Holm-adjusted p = 0.124).
- The confirmatory test compared the hybrid with the short-context code. Comparisons that involve the long-context encoder on the European ST-T Database are exploratory.
- Records 201 (DS1) and 202 (DS2) of the MIT-BIH Arrhythmia Database come from one subject. With record 201 removed from training, the 4-byte long-context code exceeds the short-context code on DS2 by +0.075 (+0.026 to +0.148), the hybrid differs from the long-context code by -0.035 (-0.071 to +0.007), and the RR bytes change the long-context code by -0.002 (-0.009 to +0.007).
- The confirmatory analysis identified the subjects of the European ST-T Database from the record headers, as the plan prescribes. This grouping differs for two of 90 records from the list published by PhysioNet; with the published list the primary interval is +0.138 to +0.244 and no conclusion changes.
- All results are computational. Nothing was measured on hardware.

## Repository layout

```
experiments/   all code: data caches, models, training runners, evaluation, figures
results/       result files behind every number in the paper (no raw data, no model weights)
results/context/   statistics and recompute scripts of the encoder-context experiment
figures/       figures used in this README and in the paper
```

| File in `results/` | Contents |
|---|---|
| `context/final_<eval>.json`, `context/recompute.py` | encoder-context experiment: every AUROC and paired difference, and the script that recomputes them from the released predictions (see `results/context/README.md`) |
| `paired_bootstrap_stats.json` | every paired difference reported in the paper: both means, difference, 95% and 90% intervals, p-value, number of runs and of patients |
| `per_seed_results_v4.json` | metrics of the later runs: extra Transformer seeds, record-mixed control, matched-size training sets, repeated cross-validation |
| `per_seed_results.json` | metrics of all 288 training runs (49 configurations), one entry per seed |
| `new_eval2.json` | three-database experiments: code-size sweep, wavelet coder, leave-one-database-out, paired tests |
| `new_eval.json` | DS1-only experiments: wavelet/DCT coder, zero-shot external tests, autoencoders |
| `analysis_ds1_only.json` | DS1-only tables (Transformer encoder, ablations, quantization) |
| `classic_prd.json` | reconstruction error of the wavelet and DCT coders per byte budget |

## Reproduce

Requirements: Python 3.10 or newer, about 2.5 GB of disk for the data, and about 20 CPU-hours on two cores for everything (no GPU needed). `run_all.sh` covers the first 6 to 8 hours; the later experiments are listed in `experiments/README.md`.

```bash
git clone https://github.com/azzawi91/task-oriented-semantic-ecg.git
cd task-oriented-semantic-ecg
pip install -r requirements.txt
cd experiments
bash run_all.sh
```

`run_all.sh` downloads the three open PhysioNet databases, builds the window caches, trains every configuration, and writes the tables and figures to `experiments/work/paper/`. Every step is resumable. See [`experiments/README.md`](experiments/README.md) for what each script does and how to run a single experiment. The encoder-context experiment is run separately; see [`experiments/context/README.md`](experiments/context/README.md) (about 28 CPU-hours).

The class probabilities of every code in every run, with window labels and patient and record identifiers, are attached to the release as `data_release.zip`. `results/context/recompute.py` reproduces every reported number of the encoder-context experiment from them without retraining.

Exact numbers depend on the PyTorch version and CPU; the published numbers were produced with PyTorch 2.15 (CPU). Expect differences in the third decimal.

## Data

No data are stored in this repository. All five databases are public on [PhysioNet](https://physionet.org): MIT-BIH Arrhythmia Database, MIT-BIH Supraventricular Arrhythmia Database, St Petersburg INCART 12-lead Arrhythmia Database, European ST-T Database, and PTB-XL.

## Citation

See `CITATION.cff`. The citation will be updated when the paper is published.

## License

MIT (see `LICENSE`).
