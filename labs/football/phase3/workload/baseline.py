"""NFL-E22 strong baseline: shrunk rate x expected opportunities with a WIDE grid, teammate-absence share
renormalisation and a blend of own and opposing-defence team volume. Tuned on validation (2018-21) only.

uv run python -m labs.football.phase3.workload.baseline val     # tune, saves baseline_config.json + val predictions
"""
import itertools
import json
import sys

import numpy as np
import pandas as pd

from labs.football.phase2.players import fit_bins, pred_bins, crps
from labs.football.phase3.workload import data as D
from labs.football.phase3.workload.common import (OUT, Q, SPEC, VAL, load_rows, pop_mask)

NUM = {"rec": "rec", "rec_yds": "rec_yds", "rush_yds": "rush_yds", "pass_yds": "pass_yds"}


def priors(R, stat):
    num = SPEC[stat][4]
    if num is None:
        return {}
    opp = SPEC[stat][0]
    d = R[(R.season.between(2013, 2017)) & (R.played == 1)]
    ycol = {"tgt": "y_targets", "car": "y_carries", "att": "y_pass_att"}[opp]
    g = d.groupby("pos")[[f"y_{stat}", ycol]].sum()
    return {p: float(r.iloc[0] / max(r.iloc[1], 1)) for p, r in g.iterrows()}


def base_mean(R, stat, cfg, pri):
    opp, share, vkey, _, num = SPEC[stat]
    h = cfg["hl"]
    own, alw = R[f"own_{vkey}_h{cfg['vh']}"], R[f"allow_{vkey}_h{cfg['vh']}"]
    team = (1 - cfg["wopp"]) * own + cfg["wopp"] * alw
    if cfg["form"] == "raw":
        vol = R[f"{opp}_h{h}"].to_numpy(float)
    else:
        sh = R[f"{share}_h{h}"].to_numpy(float)
        if cfg["beta"]:
            vac = R["vac_tgt" if share == "tgt_share" else "vac_car"].to_numpy(float) if share != "att_share" else 0.0
            sh = sh / np.clip(1 - cfg["beta"] * np.minimum(vac, 0.8), 0.2, 1)
        vol = sh * team.to_numpy(float)
    if num is None:
        return vol
    prior = R.pos.map(pri).fillna(np.mean(list(pri.values()))).to_numpy(float)
    nm, dn = num, {"tgt": "tgt", "car": "car", "att": "att"}[opp]
    r = (R[f"d_{nm}_{cfg['rh']}_{cfg['off']}"].to_numpy(float) + cfg["k"] * prior) / (
        R[f"d_{dn}_{cfg['rh']}_{cfg['off']}"].to_numpy(float) + cfg["k"])
    return vol * r


def val_loss(R, stat, cfg, pri, cache):
    d = cache["d"]
    mu = base_mean(d, stat, cfg, pri)
    y, pos, season = cache["y"], cache["pos"], cache["season"]
    out = []
    for s in VAL:
        tr, te = season < s, season == s
        out.append(crps(y[te], pred_bins(fit_bins(mu[tr], y[tr], pos[tr], cfg["bypos"]), mu[te], pos[te])))
    return float(np.concatenate(out).mean())


def tune(R, stat, log):
    pri = priors(R, stat)
    d = R[pop_mask(R, stat) & (R.played == 1) & R.season.between(2013, max(VAL))].reset_index(drop=True)
    cache = {"d": d, "y": d[f"y_{stat}"].to_numpy(float), "pos": d.pos.to_numpy(str), "season": d.season.to_numpy()}
    cfg = {"hl": 4, "vh": 4, "wopp": 0.0, "form": "share", "beta": 0, "k": 60, "rh": 24, "off": 1.0, "bypos": True}
    rate = SPEC[stat][4] is not None
    axes = [("hl", list(D.HLS)), ("form", ["raw", "share"]), ("beta", [0, 0.5, 1.0]), ("vh", [2, 4, 8, 16]),
            ("wopp", [0.0, 0.25, 0.5]), ("bypos", [False, True])]
    if rate:
        axes += [("k", [10, 30, 60, 150, 400, 1000]), ("rh", [8, 24]), ("off", [1.0, 0.5])]
    best, n = val_loss(R, stat, cfg, pri, cache), 1
    for sweep in range(2):                              # coordinate descent, two sweeps
        for ax, vals in axes:
            res = []
            for v in vals:
                c = {**cfg, ax: v}
                if c["form"] == "raw" and ax in ("beta", "vh", "wopp"):
                    continue
                res.append((val_loss(R, stat, c, pri, cache), v)); n += 1
            if not res:
                continue
            lo = min(res, key=lambda r: r[0])
            if lo[0] < best - 1e-9:
                best, cfg[ax] = lo[0], lo[1]
        log.append(f"{stat} sweep{sweep}: {best:.4f} {cfg}")
    return {**cfg, "val_crps": best, "evaluated": n}


def predict(R, stat, cfg, rows_mask, train_seasons_fn):
    """Walk-forward conditional quantiles for rows_mask (pop rows), fit bins on earlier played rows."""
    pri = priors(R, stat)
    mu = base_mean(R, stat, cfg, pri)
    pm = pop_mask(R, stat)
    out = np.full((len(R), len(Q)), np.nan)
    y = R[f"y_{stat}"].to_numpy(float)
    pos = R.pos.to_numpy(str)
    ok = pm & (R.played == 1).to_numpy() & (R.season >= 2013).to_numpy()
    for s in sorted(R.season[rows_mask].unique()):
        tr = ok & (R.season < s).to_numpy()
        te = rows_mask & (R.season == s).to_numpy()
        out[te] = pred_bins(fit_bins(mu[tr], y[tr], pos[tr], cfg["bypos"]), mu[te], pos[te])
    return out, mu


def main():
    R, _ = load_rows()
    log, cfgs = [], {}
    for stat in SPEC:
        cfgs[stat] = tune(R, stat, log)
        print(log[-1], cfgs[stat]["evaluated"], flush=True)
        (OUT / "baseline_config.json").write_text(json.dumps(cfgs, indent=1))
    (OUT / "baseline_tune.log").write_text("\n".join(log))


if __name__ == "__main__":
    main()
