"""Context-aware, equally tuned baseline (NFL-E40..): the Phase III tuned baseline recipe given the SAME game-context
information as the structural simulator (Elo margin, pre-game points, weather, QB change/out, status/role, teammate
absences, rest), via (a) a context Poisson team-volume forecast replacing the EW team volume and (b) a ridge-Poisson
multiplicative correction of the player mean. Hyper-parameters tuned on 2018-2021 only (coordinate descent, grid edges
reported). Intermediates in data/processed/football_p4/.

uv run python -m apex.resources run --name nfl_p4_tune -- uv run python -m labs.football.phase4.player.ctxbase tune
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd

from apex import metrics as Mx
from labs.football.phase2.players import fit_bins, pred_bins, crps
from labs.football.phase3.workload import data as D3
from labs.football.phase4.player import common4 as C

warnings.filterwarnings("ignore")
ALPHAS_VOL = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
ALPHAS_CORR = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 0.3, 1.0, 3.0, 10.0]
FS = {"full": (), "small": ("status", "role", "absence", "rest")}


class Ctx:
    """Caches data and walk-forward volume forecasts."""
    def __init__(self):
        self.R = C.load()
        self.pri = {st: C.B3.priors(self.R, st) for st in C.STATS}
        self.V = {}
        self.y = {st: self.R[f"y_{st}"].to_numpy(float) for st in C.STATS}
        self.pos = self.R.pos.to_numpy(str)
        self.season = self.R.season.to_numpy()
        self.ok = {st: C.pop_played(self.R, st) for st in C.STATS}
        self.pop = {st: self.R["pop_" + st].to_numpy() for st in C.STATS}

    def vol(self, alpha, drop=()):
        k = (alpha, tuple(sorted(drop)))
        if k not in self.V:
            self.V[k] = C.vol_walkforward(self.R, alpha, drop)
        return self.V[k]

    def mu0(self, stat, cfg, drop_vol=()):
        V = self.vol(cfg.get("alpha_vol", 1e-2), drop_vol) if cfg.get("vol", "ew") == "ctx" else None
        return C.mean_ctx(self.R, stat, cfg, self.pri[stat], V)

    def predict(self, stat, cfg, seasons, alpha_corr=None, drop=(), extra=None, X=None, mu0=None, return_mu=False):
        """Walk-forward conditional quantiles for pop rows of `seasons` (played or not), bins fit on played rows < s."""
        R = self.R
        mu0 = self.mu0(stat, cfg, drop_vol=drop) if mu0 is None else mu0
        mu0 = np.clip(mu0, 0.02, None)
        if alpha_corr is not None and X is None:
            X, _ = C.info_matrix(R, drop=drop, extra=extra)
        y, pos, ssn, ok = self.y[stat], self.pos, self.season, self.ok[stat]
        out = np.full((len(R), len(C.Q)), np.nan)
        mu_all = mu0.copy()
        for s in seasons:
            tr = ok & (ssn < s) & (ssn >= 2013)
            te = self.pop[stat] & (ssn == s)
            mu = mu0
            if alpha_corr is not None:
                m = np.zeros(len(R), bool); m[tr | te] = True
                tmp = np.full(len(R), np.nan)
                tmp[m] = C.corrector_fit_predict(mu0, y, X, tr, m, alpha_corr)
                mu = tmp
                mu_all[te] = tmp[te]
            out[te] = pred_bins(fit_bins(mu[tr], y[tr], pos[tr], cfg["bypos"]), mu[te], pos[te])
        return (out, mu_all) if return_mu else out

    def score(self, stat, q, seasons):
        m = self.ok[stat] & np.isin(self.season, seasons)
        return crps(self.y[stat][m], q[m]), np.flatnonzero(m)

    def val_loss(self, stat, cfg, alpha_corr=None, drop=(), extra=None, X=None):
        q = self.predict(stat, cfg, C.VAL, alpha_corr, drop, extra, X)
        return float(self.score(stat, q, C.VAL)[0].mean())


AXES = [("hl", list(D3.HLS)), ("form", ["raw", "share"]), ("beta", [0, 0.5, 1.0]), ("bypos", [False, True]),
        ("alpha_vol", ALPHAS_VOL)]
RATE_AXES = [("k", [10, 30, 60, 150, 400, 1000]), ("rh", [8, 24]), ("off", [1.0, 0.5])]


def tune_stat(cx, stat, log):
    cfg = {**C.CFG3[stat]}
    for k in ("val_crps", "evaluated", "vh", "wopp"):
        cfg.pop(k, None)
    p3 = float(C.CFG3[stat]["val_crps"])
    base0 = cx.val_loss(stat, {**cfg, "vol": "ew", "vh": C.CFG3[stat]["vh"], "wopp": C.CFG3[stat]["wopp"]})
    res = {"phase3_tuned_val": base0, "phase3_recorded": p3}
    n = 1
    # M3: phase-3 recipe + player corrector
    c3 = {**cfg, "vol": "ew", "vh": C.CFG3[stat]["vh"], "wopp": C.CFG3[stat]["wopp"]}
    Xs = {fs: C.info_matrix(cx.R, drop=d)[0] for fs, d in FS.items()}
    sc3 = {(fs, a): cx.val_loss(stat, c3, a, drop=FS[fs], X=Xs[fs]) for fs in FS for a in ALPHAS_CORR}
    n += len(sc3)
    b3 = min(sc3, key=sc3.get)
    res["m3_corr_only"] = {"fs": b3[0], "alpha": b3[1], "val": sc3[b3], "all": {f"{k[0]}_{k[1]}": v for k, v in sc3.items()}}
    # M1: ctx volume, coordinate descent
    cfg["vol"] = "ctx"; cfg["alpha_vol"] = 1e-2
    axes = AXES + (RATE_AXES if C.SPEC[stat][4] is not None else [])
    best = cx.val_loss(stat, cfg); n += 1
    for sweep in range(2):
        for ax, vals in axes:
            r = []
            for v in vals:
                c = {**cfg, ax: v}
                r.append((cx.val_loss(stat, c), v)); n += 1
            lo = min(r, key=lambda t: t[0])
            if lo[0] < best - 1e-9:
                best, cfg[ax] = lo[0], lo[1]
        log.append(f"{stat} M1 sweep{sweep}: {best:.4f} {cfg}")
        print(log[-1], flush=True)
    res["m1_ctxvol"] = {"cfg": dict(cfg), "val": best}
    # M2: ctx volume + corrector
    sc2 = {(fs, a): cx.val_loss(stat, cfg, a, drop=FS[fs], X=Xs[fs]) for fs in FS for a in ALPHAS_CORR}
    n += len(sc2)
    b2 = min(sc2, key=sc2.get)
    res["m2_ctxvol_corr"] = {"cfg": dict(cfg), "fs": b2[0], "alpha": b2[1], "val": sc2[b2], "all": {f"{k[0]}_{k[1]}": v for k, v in sc2.items()}}
    # choose by validation
    cands = {"M0": base0, "M1": best, "M2": res["m2_ctxvol_corr"]["val"], "M3": res["m3_corr_only"]["val"]}
    pick = min(cands, key=cands.get)
    res["choice"] = pick
    res["cands"] = cands
    res["final"] = {"M0": {"cfg": c3, "alpha": None, "fs": "full"}, "M1": {"cfg": cfg, "alpha": None, "fs": "full"},
                    "M2": {"cfg": cfg, "alpha": res["m2_ctxvol_corr"]["alpha"], "fs": res["m2_ctxvol_corr"]["fs"]},
                    "M3": {"cfg": c3, "alpha": res["m3_corr_only"]["alpha"], "fs": res["m3_corr_only"]["fs"]}}[pick]
    res["evaluated"] = n
    edge = [ax for ax, vals in axes if cfg.get(ax) in (vals[0], vals[-1]) and len(vals) > 2]
    a_ = res["final"]["alpha"]
    if a_ is not None and a_ in (ALPHAS_CORR[0], ALPHAS_CORR[-1]):
        edge.append("alpha_corr")
    res["edge_params"] = edge
    log.append(f"{stat} choice {pick} {cands} edge {edge}")
    print(log[-1], flush=True)
    return res


def main_tune():
    cx = Ctx()
    f = C.OUT / "ctx_config.json"
    res = json.loads(f.read_text()) if f.exists() else {}
    log = []
    for st in C.STATS:
        if st in res:
            continue
        res[st] = tune_stat(cx, st, log)
        f.write_text(json.dumps(res, indent=1, default=float))
    (C.OUT / "ctx_tune.log").write_text("\n".join(log))


if __name__ == "__main__":
    if sys.argv[1] == "tune":
        main_tune()


def spec(stat):
    r = json.loads((C.OUT / "ctx_config.json").read_text())[stat]
    return r["final"]["cfg"], r["final"]["alpha"], r["final"].get("fs", "full")
