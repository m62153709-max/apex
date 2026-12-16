"""Opponent-adjusted player performance (NFL analogue of the E32/E33 opponent question).
Adds opponent-defence-vs-position factors (shrunk EW allowance relative to league, per position) to the context-aware
baseline's corrector and compares with the unadjusted context-aware baseline.

uv run python -m apex.resources run --name nfl_p4_opp -- uv run python -m labs.football.phase4.player.oppadj tune
"""
import json
import sys

import numpy as np
import pandas as pd

from labs.football.phase4.player import common4 as C
from labs.football.phase4.player import ctxbase as X

STAT_FEATS = {"targets": ["vol"], "rec": ["vol", "cr"], "rec_yds": ["vol", "eff", "cr"], "carries": ["car_eff"],
              "rush_yds": ["car_eff"], "pass_att": ["pass_eff"], "pass_yds": ["pass_eff", "pass_cr"]}
HL = (8, 16)
KG = (2, 4, 8, 16, 32, 64)
_S = {}


def states():
    if "S" not in _S:
        S = pd.read_parquet(C.OUT / "opp_states.parquet").rename(columns={"def": "opp"})
        _S["S"] = S.drop(columns=["season"]).set_index(["game_id", "opp"])
        _S["ref"] = json.loads((C.OUT / "opp_ref.json").read_text())
    return _S["S"], _S["ref"]


def opp_feats(R, stat, hl=16, kg=8, mode="shrunk", posint=False):
    S, rf = states()
    idx = pd.MultiIndex.from_arrays([R.game_id.to_numpy(), R.opp.to_numpy()])
    St = S.reindex(idx)
    pos = R.pos.replace({"FB": "RB", "QB": "WR"}).to_numpy(str)
    feats = {}
    for f in STAT_FEATS[stat]:
        vals = np.zeros(len(R))
        names = [f] if f in ("car_eff", "pass_eff", "pass_cr") else [f"{f}_{p}" for p in ("WR", "TE", "RB")]
        for nm in names:
            ref, ad = rf["ref"][nm], rf["avg_den"][nm]
            m = [f_ for f_ in S.columns if f_.startswith(nm + "_h")]
            from labs.football.phase4.player.oppstate import METRICS
            n, d = METRICS[nm]
            N, Dn = St[f"{n}_h{hl}"].to_numpy(float), St[f"{d}_h{hl}"].to_numpy(float)
            if mode == "raw":
                r = np.where(Dn > 0.5 * ad, N / np.maximum(Dn, 1e-9), ref)
            else:
                k = kg * ad
                r = (np.nan_to_num(N) + k * ref) / (np.nan_to_num(Dn) + k)
            lr = np.log(np.clip(r / ref, 0.2, 5.0))
            lr = np.nan_to_num(lr)
            sel = np.ones(len(R), bool) if len(names) == 1 else (pos == nm.split("_")[-1])
            vals[sel] = lr[sel]
        feats["opp_" + f] = vals
        if posint:
            for p in ("RB", "TE", "QB"):
                feats[f"opp_{f}_x_{p}"] = vals * (R.pos == p).to_numpy(float)
    return feats


def tune_stat(cx, stat):
    cfg, alpha, fs = X.spec(stat)
    if alpha is None:       # baseline has no corrector: opponent factors need one -> use the best corrector alpha on the chosen mean
        alpha = 1e-2
    drop = X.FS[fs]
    mu0 = cx.mu0(stat, cfg, drop_vol=drop)
    Xb, _ = C.info_matrix(cx.R, drop=drop)
    base = cx.val_loss(stat, cfg, alpha, drop, X=Xb)
    res = {"cfg_alpha_fs": [alpha, fs], "base_val": base, "grid": {}}
    n = 1
    for mode, hls, kgs in (("raw", HL, (0,)), ("shrunk", HL, KG)):
        for hl in hls:
            for kg in kgs:
                ex = opp_feats(cx.R, stat, hl, kg, mode)
                Xe, _ = C.info_matrix(cx.R, drop=drop, extra=ex)
                v = cx.val_loss(stat, cfg, alpha, drop, X=Xe)
                res["grid"][f"{mode}_{hl}_{kg}"] = v
                n += 1
    best_s = min((k for k in res["grid"] if k.startswith("shrunk")), key=res["grid"].get)
    best_r = min((k for k in res["grid"] if k.startswith("raw")), key=res["grid"].get)
    ex = opp_feats(cx.R, stat, int(best_s.split("_")[1]), int(best_s.split("_")[2]), "shrunk", posint=True)
    Xe, _ = C.info_matrix(cx.R, drop=drop, extra=ex)
    res["posint_val"] = cx.val_loss(stat, cfg, alpha, drop, X=Xe); n += 1
    res.update({"best_shrunk": best_s, "best_raw": best_r, "evaluated": n})
    print(stat, round(base, 4), best_r, round(res["grid"][best_r], 4), best_s, round(res["grid"][best_s], 4), "posint", round(res["posint_val"], 4), flush=True)
    return res


def main_tune():
    cx = X.Ctx()
    f = C.OUT / "opp_config.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    for st in C.STATS:
        if st not in res:
            res[st] = tune_stat(cx, st)
            f.write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    if sys.argv[1] == "tune":
        main_tune()
