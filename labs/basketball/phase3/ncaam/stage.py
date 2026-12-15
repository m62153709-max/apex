"""Evaluation stages. `heads_eval(sig, head_makers, seasons)` fits each head walk-forward and returns a frame with per-game
p, crps, logs per (engine, head). Used for validation selection (seasons 2020-2022) and the frozen test (2023-2027)."""
import numpy as np
import pandas as pd
from labs.basketball.phase3.ncaam import data as D, heads as H


def prep(sig, elo_scale=None):
    d = sig[sig.completed & sig.eligible & (sig.season >= 2013)].copy()
    for c in ("gp_h", "gp_a"):
        d[c] = d[c].fillna(0)
    if "v" not in d or d.v.isna().all():
        d["v"] = 0.0
    return d


def head_zoo():
    return {
        "G0": lambda: H.Head("gauss"),
        "G1": lambda: H.Head("gauss", het=["gap", "early", "neutral", "conf"]),
        "G1v": lambda: H.Head("gauss", het=["gap", "early", "neutral", "conf", "sv"]),
        "T0": lambda: H.Head("t"),
        "T1": lambda: H.Head("t", het=["gap", "early", "neutral", "conf"]),
        "T1v": lambda: H.Head("t", het=["gap", "early", "neutral", "conf", "sv"]),
        "M1": lambda: H.Head("mix", het=["gap", "early", "neutral", "conf"]),
        "G1c": lambda: H.Head("gauss", het=["gap", "early", "neutral", "conf"], mean_extra=["conf"]),
    }


def eval_heads(sig, names, seasons, signal="mu"):
    d = prep(sig)
    if signal != "mu":
        d["mu"] = d[signal]
    zoo = head_zoo()
    out = {}
    for n in names:
        r = H.walk_forward(d, zoo[n], seasons)
        out[n] = r
    return d, out


def summarize(d, out, seasons):
    from apex.metrics import log_loss
    rows = []
    for n, r in out.items():
        dd = d.loc[r.index]
        rows.append(dict(head=n, n=len(r), logloss=log_loss(dd.y.to_numpy(float), r.p.to_numpy()), crps=r.crps.mean(),
                         logscore=r.logs.mean()))
    return pd.DataFrame(rows)
