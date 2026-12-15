"""Shared helpers for the evaluation stages."""
import json

import numpy as np
import pandas as pd

from . import build as B, data as D, discrete as DS, evalcore as EV


def outcomes(g):
    ok = g.played.to_numpy()
    ym = (g.home_score - g.away_score).to_numpy()
    yt = (g.home_score + g.away_score).to_numpy()
    return ok, np.where(ok, ym, 0).astype(int), np.where(ok, yt, 0).astype(int)


def season_mask(g, seasons):
    return g.season.isin(seasons).to_numpy() & g.played.to_numpy()


def ssm_pmfs(run, g, sel, kind="gauss", disc_params=None, s_m=None, s_t=None, keynum=None):
    """pmfs for rows `sel` from a cached run.  kind: gauss | disc."""
    W, MM, VM, MT, VT = EV.comp_arrays([run["comps"][i] for i in np.where(sel)[0]])
    p = run["params"]
    if kind == "gauss":
        return EV.gaussian_mix(W, MM, VM, MT, VT, s_m or p["s_m"], s_t or p["s_t"])
    return EV.discrete_mix(W, MM, MT, disc_params)


def fit_discrete(run, g, seasons):
    sel = season_mask(g, seasons)
    sel &= (g.season >= max(seasons) - 5).to_numpy()   # last 6 seasons only (compute)
    W, MM, VM, MT, VT = EV.comp_arrays([run["comps"][i] for i in np.where(sel)[0]])
    mu_h, mu_a = (MT[:, 0] + MM[:, 0]) / 2, (MT[:, 0] - MM[:, 0]) / 2
    hp, ap = g.home_score.to_numpy()[sel].astype(int), g.away_score.to_numpy()[sel].astype(int)
    p, f, r = DS.fit(mu_h, mu_a, hp, ap)
    return p, f


def cluster(g, sel):
    return (g.season.astype(str) + "_" + g.week.astype(str)).to_numpy()[sel]
