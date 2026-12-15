"""BB-E39..E45: roster strength from stint-based RAPM variants vs Phase II roster-aware (WOWY) and tuned baselines.
Run: uv run python -m labs.basketball.phase3.lineup.exp_team3 (needs rapm_choice.json + paths.pkl from tune2/freeze)."""
import json
import pickle
import sys

import numpy as np
import pandas as pd

from apex import experiment
from apex.metrics import crps_gaussian_each, log_loss_each, paired_bootstrap
from labs.basketball import common as C
from labs.basketball.phase2 import roster as RO
from labs.basketball.phase2.exp_team import walk, SEASONS
from labs.basketball.phase2.exp_player import SOURCES
from labs.basketball.phase3.lineup import gamefeat as GF, rapm as R
from labs.basketball.phase3.lineup.stints import OUT

RUN = ("uv run python -m labs.basketball.phase3.lineup.stints 2018..2027 && ...obs && ...boxfeat && ...tune && ...tune2 && "
       "...freeze && ...base_cache && uv run python -m labs.basketball.phase3.lineup.exp_team3  (env OMP_NUM_THREADS=1)")
WOWY_GRID = ["default", "20_365_18", "200_365_18", "60_180_18", "60_730_18", "60_365_9", "60_365_27", "200_730_18"]
MODELS = ["ridge", "bpm", "kalman", "kalman_plain", "kalman_bpmnew", "ridge_static"]
MDE = {"win": 0.003, "margin": 0.03, "total": 0.03}


def val_loss(df, name, binary):
    v = df[df.split == "val"]
    y = v.y.to_numpy(float)
    if binary:
        return float(log_loss_each(y, v["p__" + name].to_numpy(float)).mean())
    return float(crps_gaussian_each(y, v["mu__" + name].to_numpy(float), v["sigma__" + name].to_numpy(float)).mean())


def each(df, name, binary, split="test"):
    t = df[df.split == split]
    y = t.y.to_numpy(float)
    if binary:
        return log_loss_each(y, t["p__" + name].to_numpy(float))
    return crps_gaussian_each(y, t["mu__" + name].to_numpy(float), t["sigma__" + name].to_numpy(float))


def contrast(df, a, b, binary, mask=None):
    """loss(a) - loss(b) on test with date-clustered bootstrap (negative = a better)."""
    t = df[df.split == "test"]
    d = each(df, a, binary) - each(df, b, binary)
    cl = pd.to_datetime(t.event_time, utc=True).dt.strftime("%Y-%m-%d").to_numpy()
    if mask is not None:
        d, cl = d[mask], cl[mask]
    return paired_bootstrap(d, cl)


def build_features(oracle=False):
    gf = GF.base_frame()
    f = GF.player_rows()
    if oracle:
        rows = pd.read_parquet(GF.OUT2 / "research_rows.parquet")
        rows = rows[rows.h == 1][["game_id", "team_id", "athlete_id", "min"]]
        f = f.merge(rows, on=["game_id", "team_id", "athlete_id"], how="left")
        m = f["min"].fillna(0).astype(float)
        f["w_tn"] = 240.0 * m / m.groupby([f.game_id, f.team_id]).transform("sum").clip(lower=1)
        f["short_min"] = m
    D = R.Data(pickle.load(open(OUT / "obs_monthly.pkl", "rb")))
    paths = pickle.load(open(OUT / "paths.pkl", "rb"))
    feats = {}
    tfs = {}
    for name in MODELS:
        off, de = GF.lookup(f, D, paths[name], "off"), GF.lookup(f, D, paths[name], "def")
        tfs[name] = GF.team_agg(f, off, de, name + "_")
    return gf, f, tfs, D


def specs_for(tfs):
    return tfs


def main(oracle=False):
    gf0, f, tfs, D = build_features(oracle)
    tag = "oracle" if oracle else "pre"
    out = {}
    wow = {k: pd.read_parquet(OUT / f"tf_wowy_{k}.parquet") for k in WOWY_GRID if (OUT / f"tf_wowy_{k}.parquet").exists()}
    gf = gf0.copy()
    cols_added = {}
    for k, tf in wow.items():
        g2 = RO.attach(gf[["game_id", "home_id", "away_id"]].copy(), tf.rename(columns={"wowy_lvl": f"wowy_{k}_lvl", "wowy_dlt": f"wowy_{k}_dlt", "short_min": "short_min"}),
                       [f"wowy_{k}_lvl", f"wowy_{k}_dlt"])
        for c in (f"wowy_{k}_lvl", f"wowy_{k}_dlt"):
            gf[c] = g2[c].to_numpy()
    base_tf = tfs["ridge"]
    sm = RO.attach(gf[["game_id", "home_id", "away_id"]].copy(), base_tf, ["short_min"])
    gf["short_min"] = sm["short_min"].to_numpy()
    for name, tf in tfs.items():
        cols = [c for c in tf.columns if c.startswith(name + "_")]
        a = RO.attach(gf[["game_id", "home_id", "away_id"]].copy(), tf, cols)
        for c in cols:
            gf[c] = a[c].to_numpy()
    inj = ["inj_diff"]
    specs = {"full": C.FULL, "full_plus_injury": C.FULL + inj,
             "wowy_injury_E17": C.FULL + ["wowy_default_lvl", "wowy_default_dlt", "short_min"] + inj}
    for k in WOWY_GRID:
        if f"wowy_{k}_lvl" in gf:
            specs[f"wowy_{k}_inj"] = C.FULL + [f"wowy_{k}_lvl", f"wowy_{k}_dlt", "short_min"] + inj
    chall = {}
    for m in MODELS:
        chall[f"{m}_net_inj"] = C.FULL + [f"{m}_net_lvl", f"{m}_net_dlt", "short_min"] + inj
    chall["ridge_od_inj"] = C.FULL + [f"ridge_{k}_{s}" for k in ("off", "def") for s in ("lvl", "dlt")] + ["short_min"] + inj
    chall["bpm_od_inj"] = C.FULL + [f"bpm_{k}_{s}" for k in ("off", "def") for s in ("lvl", "dlt")] + ["short_min"] + inj
    chall["ridge_net_noinj"] = C.FULL + ["ridge_net_lvl", "ridge_net_dlt", "short_min"]
    chall["bpm_net_wowy_inj"] = C.FULL + ["bpm_net_lvl", "bpm_net_dlt", "wowy_default_lvl", "wowy_default_dlt", "short_min"] + inj
    specs.update(chall)
    res = {}
    for exp_id, target, binary in (("win", "home_win", True), ("margin", "margin", False)):
        df = walk(gf, specs, target, binary)
        res[exp_id] = df
        df.to_parquet(OUT / f"walk_{tag}_{exp_id}.parquet", index=False)
        vals = {n: val_loss(df, n, binary) for n in specs}
        print(tag, exp_id, "VALIDATION", {k: round(v, 5) for k, v in vals.items()}, flush=True)
        (OUT / f"val_{tag}_{exp_id}.json").write_text(json.dumps(vals, indent=1))
    return gf, f, res


if __name__ == "__main__":
    main(oracle="oracle" in sys.argv)
