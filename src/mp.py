"""Self-join Matrix Profile (MPD, MPI) with Euclidean (dE) or z-normalised Euclidean (dZ) distance.

Exclusion zone follows the paper's definition: neighbours j with |i - j| <= m are excluded.
"""
import numpy as np


def subsequences(t, m):
    L = len(t) - m + 1
    return np.lib.stride_tricks.sliding_window_view(t, m)[:L]


def znorm_rows(S, eps=1e-8):
    mu = S.mean(axis=1, keepdims=True)
    sd = S.std(axis=1, keepdims=True)
    return (S - mu) / np.maximum(sd, eps)


def distance_matrix(t, m, dist="E"):
    S = subsequences(np.asarray(t, float), m)
    if dist == "Z":
        S = znorm_rows(S)
    sq = (S ** 2).sum(1)
    D2 = sq[:, None] + sq[None, :] - 2 * S @ S.T
    return np.sqrt(np.maximum(D2, 0.0))


def exclusion_mask(L, m):
    idx = np.arange(L)
    return np.abs(idx[:, None] - idx[None, :]) > m  # True = allowed pair


def matrix_profile(t, m, dist="E"):
    D = distance_matrix(t, m, dist)
    mask = exclusion_mask(D.shape[0], m)
    Dm = np.where(mask, D, np.inf)
    mpi = Dm.argmin(1)
    mpd = Dm[np.arange(len(mpi)), mpi]
    return mpd, mpi
