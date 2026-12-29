"""Reconstruction attack of Zhang et al. (PoPETs 2026): time series from its Matrix Profile.

Objective (paper eq. 1-3):
  O(t^)    = sum_i (Dist(s^_i, s^_{MPI[i]}) - MPD[i])^2                  (equality constraints, soft)
  C(t^)    = sum_{i,j: |i-j|>m} ReLU(MPD[i] - Dist(s^_i, s^_j))          (inequality constraints, soft)
  Oopt(t^) = alpha * O + beta * C,  with alpha=4.43, beta=2.14 for dE and alpha=beta=1 for dZ (App. G)

Algorithm (paper Sec. 4.4): draw random candidates in [0,1]^n, keep the p_rate with the lowest loss,
locally optimise each under box constraints [0,1], return the one with the lowest final loss.

Solver substitution: the paper uses IPOPT (limited-memory Hessian, HSL ma57, finite-difference
sensitivities). Here we use SciPy L-BFGS-B with exact gradients from JAX autodiff, which solves the same
bound-constrained problem with the same quasi-Newton Hessian model, without the HSL licence.
"""
import time
import numpy as np
import jax
import jax.numpy as jnp
from scipy.optimize import minimize

jax.config.update("jax_enable_x64", True)

ALPHA_BETA = {"E": (4.43, 2.14), "Z": (1.0, 1.0)}


def _subseqs(t, m):
    L = t.shape[0] - m + 1
    idx = jnp.arange(L)[:, None] + jnp.arange(m)[None, :]
    return t[idx]


def _dist_matrix(t, m, dist, eps=1e-10):
    S = _subseqs(t, m)
    if dist == "Z":
        mu = S.mean(1, keepdims=True)
        sd = jnp.sqrt(((S - mu) ** 2).mean(1, keepdims=True) + 1e-8)
        S = (S - mu) / sd
    diff = S[:, None, :] - S[None, :, :]
    return jnp.sqrt((diff ** 2).sum(-1) + eps)


def make_loss(mpd, mpi, m, dist, alpha=None, beta=None):
    a0, b0 = ALPHA_BETA[dist]
    alpha = a0 if alpha is None else alpha
    beta = b0 if beta is None else beta
    mpd = jnp.asarray(mpd)
    mpi = jnp.asarray(mpi)
    L = mpd.shape[0]
    ii = jnp.arange(L)
    mask = (jnp.abs(ii[:, None] - ii[None, :]) > m).astype(jnp.float64)

    def loss(t):
        D = _dist_matrix(t, m, dist)
        O = ((D[ii, mpi] - mpd) ** 2).sum()
        C = (jax.nn.relu(mpd[:, None] - D) * mask).sum()
        return alpha * O + beta * C

    f = jax.jit(loss)
    g = jax.jit(jax.value_and_grad(loss))
    return f, g


def reconstruct(mpd, mpi, m, dist, n_candidates=60, p_rate=6, time_budget=60.0,
                maxiter=3000, seed=0, fixed=None):
    """Return (best_series, best_loss, info). `fixed` = dict index->value for auxiliary knowledge
    (A_subseq / A_sparse, paper eq. 4) enforced as hard constraints by fixing those variables."""
    n = len(mpd) + m - 1
    f, g = make_loss(mpd, mpi, m, dist)
    rng = np.random.default_rng(seed)
    cands = rng.random((n_candidates, n))
    bounds = [(0.0, 1.0)] * n
    if fixed:
        for k, v in fixed.items():
            cands[:, k] = v
            bounds[k] = (v, v)
    init_losses = np.array([float(f(c)) for c in cands])
    order = np.argsort(init_losses)[:p_rate]
    per_start = time_budget / p_rate
    results = []
    for k in order:
        t0 = time.time()
        state = {"best": None}

        def fg(x):
            v, gr = g(jnp.asarray(x))
            return float(v), np.asarray(gr, dtype=float)

        def cb(xk):
            state["best"] = np.array(xk, copy=True)
            if time.time() - t0 > per_start:
                raise StopIteration

        try:
            res = minimize(fg, cands[k], jac=True, method="L-BFGS-B", bounds=bounds,
                           callback=cb, options={"maxiter": maxiter, "maxcor": 30, "ftol": 1e-12, "gtol": 1e-9})
            x = res.x
        except StopIteration:
            x = state["best"] if state["best"] is not None else cands[k]
        results.append((float(f(jnp.asarray(x))), np.asarray(x)))
    results.sort(key=lambda r: r[0])
    return results[0][1], results[0][0], {"all_losses": [r[0] for r in results]}
