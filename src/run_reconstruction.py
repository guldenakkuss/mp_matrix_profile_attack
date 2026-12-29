"""Run the reconstruction attack on a sample of IHEPC days and save one result file per (day, distance).

Usage: python run_reconstruction.py --data PATH --out DIR --num 60 --dist E --worker 0 --workers 4
       [--budget 100] [--aux sparse30]
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from data import sample_days
from mp import matrix_profile
from attack import reconstruct


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num", type=int, default=60)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--m", type=int, default=10)
    ap.add_argument("--dist", choices=["E", "Z"], required=True)
    ap.add_argument("--budget", type=float, default=100.0)
    ap.add_argument("--candidates", type=int, default=100)
    ap.add_argument("--prate", type=int, default=6)
    ap.add_argument("--aux", default="none", choices=["none", "sparse30"])
    ap.add_argument("--label", default=None, help="name used in output files instead of --aux")
    ap.add_argument("--limit", type=int, default=None, help="only the first LIMIT series")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    days, T = sample_days(a.data, a.num, seed=a.seed, n=a.n)
    np.savez(os.path.join(a.out, "originals.npz"), T=T, days=np.array(days))
    idx = range(len(T)) if a.limit is None else range(min(a.limit, len(T)))
    for k in idx:
        if k % a.workers != a.worker:
            continue
        fn = os.path.join(a.out, f"rec_{a.dist}_{a.label or a.aux}_{k:03d}.npz")
        if os.path.exists(fn):
            continue
        t = T[k]
        mpd, mpi = matrix_profile(t, a.m, a.dist)
        fixed = None
        if a.aux == "sparse30":  # paper Table 5: one known point every 30 minutes
            fixed = {i: float(t[i]) for i in range(0, a.n, 30)}
        t0 = time.time()
        x, loss, info = reconstruct(mpd, mpi, a.m, a.dist, n_candidates=a.candidates,
                                    p_rate=a.prate, time_budget=a.budget, seed=k, fixed=fixed)
        np.savez(fn, x=x, loss=loss, secs=time.time() - t0, day=days[k],
                 all_losses=np.array(info["all_losses"]))
        print(json.dumps({"k": k, "dist": a.dist, "aux": a.aux, "loss": loss,
                          "pcc": float(np.corrcoef(x, t)[0, 1])}), flush=True)


if __name__ == "__main__":
    main()
