"""Variant definitions for the information-quality (E40..) and opponent (E4x) experiments.
Each variant maps (Ctx, stat, seasons) -> quantile array (n_rows x 9, NaN where not predicted).
Results cached as CRPS per scored row (+ quantiles for primary variants) under data/processed/football_p4/preds/."""
import json
import numpy as np
import pandas as pd

from labs.football.phase2 import common as PC
from labs.football.phase4.player import common4 as C
from labs.football.phase4.player import ctxbase as X
from labs.football.phase4.player import oppadj as O

PRED = C.OUT / "preds"
PRED.mkdir(exist_ok=True)
GROUPS = X.__dict__["C"].INFO_GROUPS
_cache = {}


def oracle_arrays(cx):
    if "o" in _cache:
        return _cache["o"]
    R = cx.R
    known = R.played.notna().to_numpy()
    out = (R.played == 0).to_numpy() & (R.added == 0).to_numpy()
    df = pd.DataFrame({"grp": R.grp, "t": np.where(out, R.tgt_share_h4, 0.0), "c": np.where(out, R.car_share_h4, 0.0)})
    s = df.groupby("grp")[["t", "c"]].transform("sum")
    # a player's own absence is not "teammate absence": played rows contribute 0 already; absent rows are not scored
    vt, vc = s.t.to_numpy(), s.c.to_numpy()
    g = PC.load_games().drop_duplicates("game_id").set_index("game_id")
    hs = R.game_id.map(g.home_score).to_numpy(float); a_s = R.game_id.map(g.away_score).to_numpy(float)
    ht = R.game_id.map(g.home_team).replace(PC.TEAM if hasattr(PC, "TEAM") else {}).to_numpy()
    ish = (R.team.to_numpy() == ht)
    mg = np.where(ish, hs - a_s, a_s - hs)
    tot = hs + a_s
    o = {"absence": (vt, vc), "script": (mg / 7, tot / 10), "home_ok": float(np.mean(np.isfinite(mg)))}
    _cache["o"] = o
    return o


def weather_noise(cx, sd_wind=0.3, p_flip=0.10, seed=17):
    rng = np.random.default_rng(seed)
    R = cx.R
    w = np.clip(R.wind.to_numpy(float) + rng.normal(0, sd_wind, len(R)), 0, None)
    # noise is applied per game (same forecast for both teams): hash by game_id
    gid = pd.factorize(R.game_id)[0]
    ng = gid.max() + 1
    dw = rng.normal(0, sd_wind, ng)[gid]
    fl = rng.random(ng)[gid] < p_flip
    w = np.clip(R.wind.to_numpy(float) + dw, 0, None)
    cold = np.where(fl, 1 - R.cold.to_numpy(float), R.cold.to_numpy(float))
    return {"wind": w, "cold": cold}


def make(name):
    """Return f(cx, stat, seasons) -> q."""
    if name == "phase3_tuned":
        def f(cx, st, seasons):
            cfg = {**X.C.CFG3[st], "vol": "ew"}
            for k in ("val_crps", "evaluated"):
                cfg.pop(k)
            return cx.predict(st, cfg, seasons)
        return f
    if name == "ctx":
        def f(cx, st, seasons):
            cfg, a, fs = X.spec(st)
            return cx.predict(st, cfg, seasons, a, drop=X.FS[fs])
        return f
    if name.startswith("drop_"):
        g = name[5:]
        def f(cx, st, seasons):
            cfg, a, fs = X.spec(st)
            drop = tuple(X.FS[fs]) + (g,)
            if g == "ctxvol":           # context team volume replaced by the EW volume of Phase III
                c = {**cfg, "vol": "ew", "vh": X.C.CFG3[st]["vh"], "wopp": X.C.CFG3[st]["wopp"]}
                return cx.predict(st, c, seasons, a, drop=X.FS[fs])
            return cx.predict(st, cfg, seasons, a, drop=drop)
        return f
    if name == "oracle_absence":
        def f(cx, st, seasons):
            cfg, a, fs = X.spec(st)
            Xm, _ = C.info_matrix(cx.R, drop=X.FS[fs], oracle={"absence": oracle_arrays(cx)["absence"]})
            c = {**cfg, "beta": cfg.get("beta", 0)}
            return cx.predict(st, c, seasons, a, drop=X.FS[fs], X=Xm)
        return f
    if name == "oracle_script":
        def f(cx, st, seasons):
            cfg, a, fs = X.spec(st)
            Xm, _ = C.info_matrix(cx.R, drop=X.FS[fs], oracle={"script": oracle_arrays(cx)["script"]})
            return cx.predict(st, cfg, seasons, a, drop=X.FS[fs], X=Xm)
        return f
    if name == "noisy_weather":
        def f(cx, st, seasons):
            cfg, a, fs = X.spec(st)
            Xm, _ = C.info_matrix(cx.R, drop=X.FS[fs], wind_noise=weather_noise(cx))
            return cx.predict(st, cfg, seasons, a, drop=X.FS[fs], X=Xm)
        return f
    if name in ("opp_raw", "opp_shrunk", "opp_shrunk_pos"):
        def f(cx, st, seasons):
            cfg, a, fs = X.spec(st)
            a = a if a is not None else 1e-2
            oc = json.loads((C.OUT / "opp_config.json").read_text())[st]
            if name == "opp_raw":
                key, mode = oc["best_raw"], "raw"
            else:
                key, mode = oc["best_shrunk"], "shrunk"
            _, hl, kg = key.split("_")
            ex = O.opp_feats(cx.R, st, int(hl), int(kg), mode, posint=(name == "opp_shrunk_pos"))
            Xm, _ = C.info_matrix(cx.R, drop=X.FS[fs], extra=ex)
            return cx.predict(st, cfg, seasons, a, drop=X.FS[fs], X=Xm)
        return f
    raise KeyError(name)


def crps_variant(cx, name, stat, split, keepq=False):
    seasons = C.VAL if split == "val" else C.TEST
    f = PRED / f"{name}__{stat}__{split}.npz"
    if f.exists():
        z = np.load(f)
        return z["crps"], z["idx"], (z["q"] if "q" in z.files else None)
    q = make(name)(cx, stat, seasons)
    cr, idx = cx.score(stat, q, seasons)
    d = {"crps": cr, "idx": idx}
    if keepq:
        d["q"] = q[idx].astype(np.float32)
    np.savez_compressed(f, **d)
    return cr, idx, d.get("q")
