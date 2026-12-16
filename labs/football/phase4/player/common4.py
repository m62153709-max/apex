"""Phase IV NFL player workstream: shared data, walk-forward team volume, context features, baseline recipes.

All information groups can be switched off (`drop`) for the marginal-value ablations.
Intermediates: data/processed/football_p4/
"""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.preprocessing import StandardScaler

from apex import PROCESSED
from labs.football.phase2.players import fit_bins, pred_bins, crps
from labs.football.phase3.workload import baseline as B3
from labs.football.phase3.workload import model as M3
from labs.football.phase3.workload.common import SPEC, VAL, TEST, Q, COUNT, OUT as OUT3

OUT = PROCESSED / "football_p4"
OUT.mkdir(parents=True, exist_ok=True)
STATS = list(SPEC)
CFG3 = json.loads((OUT3 / "baseline_config.json").read_text())

VOL_GROUPS = {
    "script": ["margin", "margin2", "team_pts", "opp_pts"],
    "weather": ["home", "dome", "wind", "cold", "windout"],
    "qb": ["qbchg", "qb_out"],
}
BASE_VOL = ["own_att_h2", "own_att_h4", "own_att_h8", "own_att_h16", "allow_att_h4", "allow_att_h16",
            "own_car_h2", "own_car_h4", "own_car_h8", "own_car_h16", "allow_car_h4", "allow_car_h16",
            "own_tgt_h2", "own_tgt_h4", "own_tgt_h8", "own_tgt_h16", "allow_tgt_h4", "allow_tgt_h16"]
INFO_GROUPS = ["script", "weather", "qb", "status", "role", "absence", "rest"]


def load():
    R = M3.prep_all()
    R["margin2"] = R.margin ** 2
    R["windout"] = R.wind * (1 - R.dome)
    R["wind"] = R.wind / 10
    R["windout"] = R.windout / 10
    return R


def game_frame(R):
    G = R.drop_duplicates("grp").sort_values("grp")
    return G


def vol_matrix(G, drop=()):
    cols = [np.log(G[c].to_numpy(float)) for c in BASE_VOL]
    names = list(BASE_VOL)
    for grp, cs in VOL_GROUPS.items():
        if grp in drop:
            continue
        for c in cs:
            cols.append(G[c].to_numpy(float))
            names.append(c)
    return np.column_stack(cols)


def vol_walkforward(R, alpha=1e-2, drop=(), seasons=None):
    """Walk-forward Poisson volume forecasts (att, car, tgt) per row. Season s uses team-games of 2013..s-1
    (s<=2015: leave-one-season-out over 2013..2016, backward in time but only used to calibrate bins)."""
    G = game_frame(R)
    X = vol_matrix(G, drop)
    out = {k: np.full(len(G), np.nan) for k in ("att", "car", "tgt")}
    ycol = {"att": "T_att", "car": "T_car", "tgt": "T_tgt"}
    ssn = G.season.to_numpy()
    for s in sorted(set(ssn)) if seasons is None else seasons:
        te = ssn == s
        tr = (ssn >= 2013) & ((ssn < s) if s > 2015 else ((ssn != s) & (ssn <= 2016)))
        tr = tr & G.T_att.notna().to_numpy()
        if tr.sum() < 500:
            continue
        sc = StandardScaler().fit(X[tr])
        for k, c in ycol.items():
            m = PoissonRegressor(alpha=alpha, max_iter=500).fit(sc.transform(X[tr]), G[c].to_numpy(float)[tr])
            out[k][te] = m.predict(sc.transform(X[te]))
    df = pd.DataFrame({"grp": G.grp.to_numpy(), **{"V_" + k: v for k, v in out.items()}})
    return R[["grp"]].merge(df, on="grp", how="left")[["V_att", "V_car", "V_tgt"]].to_numpy()


def mean_ctx(R, stat, cfg, pri, V=None):
    """Same recipe as the Phase III tuned baseline, but team volume may be replaced by a context-aware forecast V."""
    opp, share, vkey, _, num = SPEC[stat]
    if V is None or cfg.get("vol", "ew") == "ew":
        return B3.base_mean(R, stat, cfg, pri)
    h = cfg["hl"]
    if cfg["form"] == "raw":
        vol = R[f"{opp}_h{h}"].to_numpy(float)
    else:
        sh = R[f"{share}_h{h}"].to_numpy(float)
        if cfg["beta"]:
            vac = R["vac_tgt" if share == "tgt_share" else "vac_car"].to_numpy(float) if share != "att_share" else 0.0
            sh = sh / np.clip(1 - cfg["beta"] * np.minimum(vac, 0.8), 0.2, 1)
        vol = sh * V[:, {"att": 0, "car": 1, "tgt": 2}[vkey]]
    if num is None:
        return vol
    prior = R.pos.map(pri).fillna(np.mean(list(pri.values()))).to_numpy(float)
    dn = {"tgt": "tgt", "car": "car", "att": "att"}[opp]
    r = (R[f"d_{num}_{cfg['rh']}_{cfg['off']}"].to_numpy(float) + cfg["k"] * prior) / (
        R[f"d_{dn}_{cfg['rh']}_{cfg['off']}"].to_numpy(float) + cfg["k"])
    return vol * r


# ------------------------------------------------------------------ player-level context corrector
def info_matrix(R, drop=(), extra=None, wind_noise=None, oracle=None):
    """Feature groups for the multiplicative correction. Returns (X, names)."""
    pos = {p: (R.pos == p).to_numpy(float) for p in ("RB", "TE", "QB")}
    cols, names = [], []

    def add(n, v):
        cols.append(np.asarray(v, float)); names.append(n)
    for p in pos:
        add("pos_" + p, pos[p])
    mg = R.margin.to_numpy(float) / 7
    wind = R.wind.to_numpy(float) if wind_noise is None else wind_noise["wind"]
    cold = R.cold.to_numpy(float) if wind_noise is None else wind_noise["cold"]
    windout = wind * (1 - R.dome.to_numpy(float)) if wind_noise is not None else R.windout.to_numpy(float)
    if "script" not in drop:
        for n, v in (("margin", mg), ("margin2", mg ** 2), ("tpts", R.team_pts.to_numpy(float) / 10), ("opts", R.opp_pts.to_numpy(float) / 10)):
            add(n, v)
        for p in pos:
            add("margin_x_" + p, mg * pos[p])
    if oracle and "script" in oracle:        # realised final margin and total (descriptive upper bound only)
        add("oracle_margin", oracle["script"][0]); add("oracle_total", oracle["script"][1])
        for p in pos:
            add("oracle_margin_x_" + p, oracle["script"][0] * pos[p])
    if "weather" not in drop:
        add("home", R.home); add("dome", R.dome); add("wind", wind); add("cold", cold); add("windout", windout)
        for p in pos:
            add("windout_x_" + p, windout * pos[p])
    if "qb" not in drop:
        add("qbchg", R.qbchg.fillna(0)); add("qbout", R.qb_out.fillna(0))
        for p in pos:
            add("qbchg_x_" + p, R.qbchg.fillna(0).to_numpy(float) * pos[p])
    if "status" not in drop:
        for c in ("st_out", "st_doubt", "st_q", "pr_dnp", "pr_lim", "pr_full", "report"):
            add(c, R[c])
    if "role" not in drop:
        add("depth", np.minimum(R.depth.to_numpy(float), 3)); add("depth_ok", np.minimum(R.depth_ok.to_numpy(float), 3))
        add("lsnap2", np.log(R.snap_pct_h2.to_numpy(float) + 0.05)); add("lsnap8", np.log(R.snap_pct_h8.to_numpy(float) + 0.05))
        for c in ("pct4", "pct_last", "frac4", "played_last"):
            add(c, R[c])
    if "absence" not in drop:
        vt = R.vac_tgt.to_numpy(float) if not (oracle and "absence" in oracle) else oracle["absence"][0]
        vc = R.vac_car.to_numpy(float) if not (oracle and "absence" in oracle) else oracle["absence"][1]
        add("vac_tgt", vt); add("vac_car", vc)
        for p in pos:
            add("vact_x_" + p, vt * pos[p]); add("vacc_x_" + p, vc * pos[p])
    if "rest" not in drop:
        add("rest", np.minimum(R.days_off.to_numpy(float), 30) / 7); add("new_season", R.new_season)
    if extra is not None:
        for n, v in extra.items():
            add(n, v)
    return np.column_stack(cols), names


def corrector_fit_predict(mu0, y, X, train, test, alpha):
    """Poisson (offset log mu0) ridge correction: mu = mu0 exp(Xb). Fit on `train`, predict `test` (boolean masks)."""
    sc = StandardScaler().fit(X[train])
    w = np.clip(mu0[train], 0.05, None)
    r = np.clip(y[train], 0, None) / w
    m = PoissonRegressor(alpha=alpha, max_iter=300, tol=1e-6).fit(sc.transform(X[train]), r, sample_weight=w)
    return mu0[test] * m.predict(sc.transform(X[test]))


def eval_stat(R, stat, mu_fn, seasons, bypos=True, mask_only=None):
    """CRPS arrays per season using walk-forward bins. mu_fn(season) -> (mu_all_rows array valid for rows season<=s)."""
    raise NotImplementedError


def pop_played(R, stat):
    return R["pop_" + stat].to_numpy() & (R.played == 1).to_numpy()
