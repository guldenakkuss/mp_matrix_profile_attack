# Reproduction: reconstruction attack on Matrix Profiles (Zhang et al., PoPETs 2026)

Partial reproduction of "Privacy Attacks on Matrix Profiles via Reconstruction Techniques"
(PoPETs 2026(1), doi 10.56553/popets-2026-0005) on the IHEPC smart-meter dataset.

## What is reproduced
| Paper result | This archive |
|---|---|
| Table 4, IHEPC rows (PCC, RMSE, Partial-PCC/RMSE; dE and dZ) | `results/summary.json` keys `E_none`, `Z_none` |
| Table 7, IHEPC rows (MPD RMSE/PCC, MPI accuracy) | same keys: `mpd_rmse`, `mpd_pcc`, `mpi_acc` |
| Fig. 7, top-1 / top-5 identification of the true series | same keys: `top1`, `top5`, `median_rank` |
| Table 5, A_sparse (1 point / 30 min) | keys `E_sparse30`, `Z_sparse30` vs `E_none_same20`, `Z_none_same20` |
| (new) reflection ambiguity and MP-free baselines | `pcc_raw*`, `pcc_abs*`, `flipped`, `baselines` |

## Differences from the paper's setup (deliberate, documented in the report)
* 60 random days (paper: 140), seed 2026; 10:00-13:19, n = 200, m = 10, Global_active_power, min-max normalised.
* Solver: SciPy L-BFGS-B with exact JAX gradients, box [0,1] (paper: IPOPT + HSL ma57, limited-memory Hessian).
* Budget: 100 s per series on a 4-core VM shared by 4 workers (paper: ~60 min per series on a 12-core Xeon).
* 100 random candidates, best 6 refined (paper's p_rate = 6), output = lowest loss (no ground truth used).
* Objective, weights (alpha = 4.43, beta = 2.14 for dE; 1, 1 for dZ) and exclusion zone |i-j| > m as in the paper.

## Layout
```
src/data.py               load IHEPC, cut daily windows, normalise
src/mp.py                 self-join Matrix Profile (checked against stumpy, max |diff| < 1e-10)
src/attack.py             objective O + ReLU penalty C, multi-start L-BFGS-B reconstruction
src/run_reconstruction.py experiment driver (one .npz per series)
src/evaluate.py           metrics, ranking, baselines, figures
run_all.sh                runs every experiment (about 70 min on 4 cores)
requirements.txt
results/                  raw reconstructions (.npz), per-series metrics (rows_*.json), summary.json
figures/                  pcc_distribution.png, examples.png
```

## How to run
```
pip install -r requirements.txt
# download the dataset (not redistributed here):
#   https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip
# unzip into data/household_power_consumption.txt
./run_all.sh
python3 src/evaluate.py --results results --figs figures
```
