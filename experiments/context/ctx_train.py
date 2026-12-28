"""Train every model of the encoder-context experiment (short-context and long-context encoder, 4 and 32 bytes).

Usage:  python ctx_train.py 0 &  python ctx_train.py 1      (worker 0 trains the 4-byte codes, worker 1 the 32-byte codes)

Runs: DS2 with seeds 0-9 (models kept for the European ST-T Database), ten repetitions of patient-level five-fold
cross-validation (seed and partition r for repetition r), each held-out database with seeds 0-9, and DS2 with record 201 removed from training (seeds 0-9).
Finished runs are skipped, so the script can be restarted. About 14 CPU-hours per worker on one core."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import ctx_common as C
w = int(sys.argv[1]); D = (4, 32)[w]; lg = lambda m: print(m, flush=True)
for s in range(10):
    for k in ("tcn", "base"): C.run(k, D, "ds2", s, 0, 0, log=lg, need_pt=True)
for r in range(10):
    for f in range(5):
        for k in ("tcn", "base"): C.run(k, D, "cv", r, f, r, log=lg)
for s in range(10):
    for nm in ("lodo_svdb", "lodo_incart"):
        for k in ("tcn", "base"): C.run(k, D, nm, s, 0, 0, log=lg)
for s in range(10):  # DS2 with record 201 (same subject as DS2 record 202) removed from training
    for k in ("tcn", "base"): C.run(k, D, "ds2x", s, 0, 0, log=lg)
print("WORKER DONE", flush=True)
