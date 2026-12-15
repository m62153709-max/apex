"""Fit all structured models and ablations per walk-forward fold; save per-row rates/dispersions for eval rows.
usage: python -m labs.basketball.phase3.perf.run_folds 2023 2024 ..."""
import json, sys, time
import numpy as np, pandas as pd
from labs.basketball.phase2 import models as M
from labs.basketball.phase3.perf import core as C

VARIANTS = {"full": {}, "no_pool": {"pool": False}, "no_dyn": {"dyn": False}, "no_opp": {"opp": False},
            "no_usage": {"usage": "none"}, "usage_raw": {"usage": "raw"}, "no_pdisp": {"pdisp": False}}
import os
if os.environ.get("BBP_TEST"):
    VARIANTS = {"full": {}}   # frozen test run: primary spec only (ablations were validation-only)
PAR = json.loads(M.PARAMS.read_text())


def simple(f, st, stat, tr):
    y, m = f[stat].to_numpy(float), f["min"].to_numpy(float)
    mtr = tr & st.played
    best = None
    for d in range(6):
        for k in M.KGRID:
            r = M.rate(f, stat, d, k, PAR["prior"])
            ll = -(C.nb_ll(y[mtr], np.clip(m * r, 1e-6, None)[mtr], 0.05)).mean()
            if best is None or ll < best[0]:
                best = (ll, d, k)
    _, d, k = best
    base = M.rate(f, stat, d, k, PAR["prior"])
    X = C.design(f, stat, {})
    mod = C.fit_beta(X, y, m * base, mtr)
    fac = np.clip(mod.predict(X), 0.2, 5)
    mu = m * base * fac
    phi = C.moment_phi(y, mu, st.grp, mtr)[st.grp]
    return {"rate": base * fac, "phi": phi, "dk": (d, k)}


def fold(f_all, s):
    f = f_all[f_all.season <= s].reset_index(drop=True)
    st = C.Struct(f)
    tr = ((f.season >= 2017) & (f.season < s)).to_numpy()
    ev = (f.season == s).to_numpy()
    out = f.loc[ev, ["game_id", "athlete_id", "season", "played"]].reset_index(drop=True)
    meta = {}
    for stat in C.STATS:
        for name, cfg in VARIANTS.items():
            if name != "full" and stat not in ("pts", "ast"):
                continue
            if name == "usage_raw" and stat != "pts":
                continue
            t = time.time()
            o = C.fit_gp(f, st, stat, tr, cfg)
            out[f"{name}__{stat}__rate"] = (o["lam"] * o["fac"])[ev]
            out[f"{name}__{stat}__phi"] = o["phi_i"][ev]
            meta[f"{name}__{stat}"] = o["params"]
            print(s, stat, name, round(time.time() - t), flush=True)
        o = simple(f, st, stat, tr)
        out[f"simple__{stat}__rate"], out[f"simple__{stat}__phi"] = o["rate"][ev], o["phi"][ev]
        meta[f"simple__{stat}"] = {"dk": o["dk"]}
    # decomposition components
    f["a2c"], f["ftac"] = f["a2"], f["fta"]
    for stat in ("fta", "a2"):
        o = C.fit_gp(f, st, stat, tr, {})
        out[f"full__{stat}__rate"] = (o["lam"] * o["fac"])[ev]
        out[f"full__{stat}__phi"] = o["phi_i"][ev]
        meta[f"full__{stat}"] = o["params"]
    for nm, k, a in (("ft", "ftm", "fta"), ("p2", "m2", "a2"), ("p3", "fg3m", "fg3a")):
        for vn, cfg in ((("full", {}),) if os.environ.get("BBP_TEST") else (("full", {}), ("no_pool", {"pool": False}), ("no_dyn", {"dyn": False}))):
            o = C.fit_bb(f, st, k, a, tr, cfg)
            out[f"{vn}__{nm}__alpha"], out[f"{vn}__{nm}__beta"] = o["alpha"][ev], o["beta"][ev]
            meta[f"{vn}__{nm}"] = o["params"]
        print(s, "bb", nm, flush=True)
    out.to_parquet(C.P3 / f"fold_{s}.parquet", index=False)
    (C.P3 / f"fold_{s}_meta.json").write_text(json.dumps(meta, default=float, indent=1))


if __name__ == "__main__":
    C_f = C.load()
    for s in [int(a) for a in sys.argv[1:]]:
        if not (C.P3 / f"fold_{s}.parquet").exists():
            fold(C_f, s)
