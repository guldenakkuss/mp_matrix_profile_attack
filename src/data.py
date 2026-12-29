"""Load IHEPC (UCI Individual Household Electric Power Consumption) and cut daily windows.

Following the paper (Sec. 5.1): random days, 200 one-minute points from 10:00 to 13:19,
Global_active_power, each series min-max normalised to [0, 1].
"""
import numpy as np
import pandas as pd


def load_ihepc(path):
    df = pd.read_csv(path, sep=";", usecols=["Date", "Time", "Global_active_power"],
                     na_values="?", dtype={"Date": str, "Time": str})
    return df


def daily_windows(df, start="10:00:00", n=200):
    out = {}
    starts = df.index[df["Time"] == start]
    vals = df["Global_active_power"].to_numpy()
    dates = df["Date"].to_numpy()
    for s in starts:
        w = vals[s:s + n]
        if len(w) < n or np.isnan(w).any():
            continue
        if np.ptp(w) <= 0:
            continue
        out[dates[s]] = w.astype(float)
    return out


def minmax(x):
    return (x - x.min()) / (x.max() - x.min())


def sample_days(path, num, seed=0, n=200):
    df = load_ihepc(path)
    wins = daily_windows(df, n=n)
    keys = sorted(wins)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(keys), size=num, replace=False)
    days = [keys[i] for i in sorted(pick)]
    return days, np.stack([minmax(wins[d]) for d in days])
