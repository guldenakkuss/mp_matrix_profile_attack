"""Evaluate reconstructions against originals and baselines; write tables (JSON/Markdown) and figures.

Metrics follow the paper (Sec. 5.1): PCC, RMSE, Partial-PCC (max PCC over windows of length 2m),
Partial-RMSE (min RMSE over windows of length 2m), MP fidelity (MPD RMSE/PCC, MPI accuracy),
and the inference ranking of Fig. 7 (rank of the true series among all originals, by PCC).

Additions of this reproduction (not in the paper):
  * raw signed PCC vs. orientation-resolved PCC. dE and dZ matrix profiles are invariant to the
    reflection t -> c - t, so a perfect reconstruction can come out upside down. We resolve the
    orientation with an attacker-side rule that needs no ground truth (domain knowledge A_shape:
    household load has positive skew: a low baseline with short peaks), and also report |PCC|
    as the upper bound an oracle would get.
  * MP-free baselines: an unrelated day of the same household, and the mean daily profile.
"""
import argparse, glob, json, os, sys
import numpy as np
from scipy.stats import skew
sys.path.insert(0, os.path.dirname(__file__))
from mp import matrix_profile

M = 10


def pcc(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def minmax(x):
    return (x - x.min()) / (x.max() - x.min())


def partial(a, b, w):
    p, r = [], []
    for i in range(len(a) - w + 1):
        x, y = a[i:i + w], b[i:i + w]
        if np.ptp(x) > 0 and np.ptp(y) > 0:
            p.append(pcc(x, y))
        r.append(rmse(x, y))
    return max(p), min(r)


def orient(x):
    """Attacker-side choice between x and its mirror: keep the one with positive skew."""
    return x if skew(x) >= 0 else 1.0 - x


def load(resdir, dist, aux):
    O = np.load(os.path.join(resdir, "originals.npz"))
    T = O["T"]
    recs = {}
    for f in sorted(glob.glob(os.path.join(resdir, f"rec_{dist}_{aux}_*.npz"))):
        k = int(f[-7:-4])
        recs[k] = np.load(f)
    return T, recs


def evaluate(T, recs, dist, use_orient=True):
    """use_orient=False for runs with known points (A_sparse): those already fix offset, scale and
    orientation, so the attacker keeps the raw reconstruction."""
    rows = []
    for k, r in recs.items():
        t, x = T[k], r["x"]
        xo = orient(minmax(x)) if use_orient else x
        mpd, mpi = matrix_profile(t, M, dist)
        mpd2, mpi2 = matrix_profile(x, M, dist)
        pp, pr = partial(xo, t, 2 * M)
        rows.append(dict(k=k, loss=float(r["loss"]), secs=float(r["secs"]),
                         pcc_raw=pcc(x, t), pcc_abs=abs(pcc(x, t)), pcc=pcc(xo, t),
                         rmse_raw=rmse(x, t), rmse=rmse(xo, t),
                         part_pcc=pp, part_rmse=pr,
                         mpd_rmse=rmse(mpd2, mpd), mpd_pcc=pcc(mpd2, mpd),
                         mpi_acc=float(np.mean(mpi2 == mpi)),
                         flipped=bool(pcc(x, t) < 0)))
    return rows


def ranks(T, recs, key):
    """Fig. 7: rank (1 = best) of the true series among all originals, by PCC with the reconstruction."""
    out = []
    for k, r in recs.items():
        x = key(r["x"])
        s = np.array([pcc(x, t) for t in T])
        out.append(int((s > s[k]).sum()) + 1)
    return np.array(out)


def summarise(rows):
    a = lambda f: np.array([r[f] for r in rows])
    return dict(
        N=len(rows),
        pcc_avg=a("pcc").mean(), pcc_ge07=(a("pcc") >= 0.7).mean(), pcc_max=a("pcc").max(),
        pcc_raw_avg=a("pcc_raw").mean(), pcc_raw_ge07=(a("pcc_raw") >= 0.7).mean(),
        pcc_abs_avg=a("pcc_abs").mean(), pcc_abs_ge07=(a("pcc_abs") >= 0.7).mean(),
        flipped=a("flipped").mean(),
        part_pcc_ge07=(a("part_pcc") >= 0.7).mean(),
        rmse_avg=a("rmse").mean(), rmse_le01=(a("rmse") <= 0.1).mean(), rmse_min=a("rmse").min(),
        rmse_raw_avg=a("rmse_raw").mean(),
        part_rmse_le01=(a("part_rmse") <= 0.1).mean(),
        mpd_rmse=a("mpd_rmse").mean(), mpd_pcc=a("mpd_pcc").mean(), mpi_acc=a("mpi_acc").mean(),
        secs=a("secs").mean())


def baselines(T, rng):
    n = len(T)
    other = [pcc(T[i], T[(i + 1 + rng.integers(n - 1)) % n]) for i in range(n)]
    mean_prof = [pcc(T[i], np.delete(T, i, 0).mean(0)) for i in range(n)]
    rm_other = [rmse(T[i], T[(i + 1 + rng.integers(n - 1)) % n]) for i in range(n)]
    rm_mean = [rmse(T[i], np.delete(T, i, 0).mean(0)) for i in range(n)]
    # A_sparse baseline without the MP: linear interpolation of one known point every 30 minutes
    knots = np.arange(0, T.shape[1], 30)
    interp = [np.interp(np.arange(T.shape[1]), knots, T[i][knots]) for i in range(n)]
    interp_pcc = [pcc(T[i], interp[i]) for i in range(n)]
    interp_rmse = [rmse(T[i], interp[i]) for i in range(n)]
    unif = [pcc(T[i], rng.random(T.shape[1])) for i in range(n)]
    return dict(other_day_pcc=float(np.mean(other)), other_day_pcc_ge07=float(np.mean(np.array(other) >= .7)),
                other_day_rmse=float(np.mean(rm_other)),
                mean_profile_pcc=float(np.mean(mean_prof)), mean_profile_rmse=float(np.mean(rm_mean)),
                uniform_noise_pcc=float(np.mean(unif)),
                sparse30_interp_pcc=float(np.mean(interp_pcc)), sparse30_interp_rmse=float(np.mean(interp_rmse)),
                sparse30_interp_pcc_first20=float(np.mean(interp_pcc[:20])),
                sparse30_interp_rmse_first20=float(np.mean(interp_rmse[:20])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--figs", default="figures")
    a = ap.parse_args()
    os.makedirs(a.figs, exist_ok=True)
    out = {}
    allrows = {}
    for aux in ["none", "sparse30"]:
        for dist in "EZ":
            T, recs = load(a.results, dist, aux)
            if not recs:
                continue
            rows = evaluate(T, recs, dist, use_orient=(aux == "none"))
            allrows[(dist, aux)] = (T, recs, rows)
            s = summarise(rows)
            if aux == "none":
                rk = ranks(T, recs, lambda x: orient(minmax(x)))
                rk_raw = ranks(T, recs, lambda x: x)
                s.update(top1=float((rk == 1).mean()), top5=float((rk <= 5).mean()),
                         top1_raw=float((rk_raw == 1).mean()), top5_raw=float((rk_raw <= 5).mean()),
                         median_rank=float(np.median(rk)))
            out[f"{dist}_{aux}"] = {k: float(v) for k, v in s.items()}
            with open(os.path.join(a.results, f"rows_{dist}_{aux}.json"), "w") as f:
                json.dump(rows, f, indent=1)
    T = np.load(os.path.join(a.results, "originals.npz"))["T"]
    out["baselines"] = baselines(T, np.random.default_rng(0))
    # Fair comparison for Table 5: same 20 days with and without auxiliary knowledge
    for dist in "EZ":
        if (dist, "sparse30") in allrows and (dist, "none") in allrows:
            ks = set(allrows[(dist, "sparse30")][1])
            sub = [r for r in allrows[(dist, "none")][2] if r["k"] in ks]
            out[f"{dist}_none_same{len(sub)}"] = {k: float(v) for k, v in summarise(sub).items()}
    # Budget sensitivity: same days, 400 s vs 100 s (dE)
    T8, recs8 = load(a.results, "E", "b400")
    if recs8:
        rows8 = evaluate(T8, recs8, "E")
        out["E_b400"] = {k: float(v) for k, v in summarise(rows8).items()}
        sub = [r for r in allrows[("E", "none")][2] if r["k"] in recs8]
        out[f"E_none_same{len(sub)}_as_b400"] = {k: float(v) for k, v in summarise(sub).items()}
    with open(os.path.join(a.results, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))
    make_figures(allrows, a.figs)


def make_figures(allrows, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    BLUE, ORANGE, INK, INK2 = "#257de0", "#f47230", "#191919", "#666666"
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
                         "axes.spines.right": False})
    # PCC distributions (raw vs orientation-resolved)
    fig, axs = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    bins = np.linspace(-1, 1, 21)
    for ax, dist, name in zip(axs, "EZ", ["Euclidean (dE)", "z-normalised (dZ)"]):
        if (dist, "none") not in allrows:
            continue
        rows = allrows[(dist, "none")][2]
        ax.hist([r["pcc_raw"] for r in rows], bins=bins, color=ORANGE, rwidth=0.85, alpha=0.9, label="raw PCC")
        ax.hist([r["pcc"] for r in rows], bins=bins, color=BLUE, rwidth=0.55, label="after orientation rule")
        ax.axvline(0.7, color=INK2, lw=1, ls="--")
        ax.set_title(name, color=INK)
        ax.set_xlabel("PCC between reconstruction and original")
    axs[0].set_ylabel("number of series")
    axs[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "pcc_distribution.png"), dpi=200)
    plt.close(fig)
    # Example reconstructions: best and median (by oriented PCC) for each distance
    fig, axs = plt.subplots(2, 2, figsize=(8, 4.5), sharex=True, sharey=True)
    for j, dist in enumerate("EZ"):
        if (dist, "none") not in allrows:
            continue
        T, recs, rows = allrows[(dist, "none")]
        srt = sorted(rows, key=lambda r: r["pcc"])
        for i, (lab, r) in enumerate([("best", srt[-1]), ("median", srt[len(srt) // 2])]):
            ax = axs[i, j]
            k = r["k"]
            ax.plot(T[k], color=INK2, lw=1.5, label="original")
            ax.plot(orient(minmax(recs[k]["x"])), color=BLUE, lw=1.5, label="reconstruction")
            ax.set_title(f"{'dE' if dist == 'E' else 'dZ'}, {lab}: PCC {r['pcc']:.2f}, RMSE {r['rmse']:.2f}", color=INK)
    axs[0, 0].legend(frameon=False, fontsize=8)
    for ax in axs[1]:
        ax.set_xlabel("minute after 10:00")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "examples.png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
