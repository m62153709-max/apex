"""Independent strong baseline for NFL-E23..E29: the lab's tuned mean (frozen config) multiplied by a Poisson-GLM context
adjustment (Elo margin, pre-game points for/against, weather, home, QB out/change) fitted walk-forward on seasons < s; then
the lab's empirical-quantile bins. Same information as the structural simulator (which uses margin, points, weather, QB).
Compared with the saved structural predictions with the auditor's own scorer.
  uv run python -m labs.audit.phase3.nfl_strong_baseline"""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor
from apex import ROOT
from labs.football.phase2.players import fit_bins, pred_bins
from labs.football.phase3.workload import baseline as BL, common as CM, data as D
from labs.audit.phase3.rescore import qloss, boot
P3 = ROOT / "data" / "processed" / "football_p3" / "workload"
cfgs = json.loads((P3 / "baseline_config.json").read_text())
R, _ = CM.load_rows()
R = R[~((R.season == 2026) & (R.week == 14))].reset_index(drop=True)
ID = {"targets": "NFL-E23", "rec": "NFL-E24", "rec_yds": "NFL-E25", "carries": "NFL-E26", "rush_yds": "NFL-E27", "pass_att": "NFL-E28", "pass_yds": "NFL-E29"}
CTXC = ["margin", "team_pts", "opp_pts", "home", "dome", "cold", "qb_out"]
res = {}
for stat, eid in ID.items():
    cfg = cfgs[stat]
    pri = BL.priors(R, stat)
    mu = BL.base_mean(R, stat, cfg, pri)
    pm = CM.pop_mask(R, stat)
    y = R[f"y_{stat}"].to_numpy(float); pos = R.pos.to_numpy(str)
    X = np.column_stack([np.log(np.maximum(mu, 1e-3)), R.margin / 7, (R.margin / 7) ** 2, R.team_pts / 10, R.opp_pts / 10, R.home, R.dome, R.cold,
                         (R.wind / 10) * (1 - R.dome), R.qb_out]).astype(float)
    X = np.nan_to_num(X)
    ok = pm & (R.played == 1).to_numpy() & (R.season >= 2013).to_numpy()
    q_lab, q_new = np.full((len(R), len(CM.Q)), np.nan), np.full((len(R), len(CM.Q)), np.nan)
    for s in range(2022, 2027):
        tr = ok & (R.season < s).to_numpy(); te = pm & (R.season == s).to_numpy()
        glm = PoissonRegressor(alpha=1e-3, max_iter=300).fit(X[tr], np.maximum(y[tr], 0))
        mu2 = glm.predict(X)
        q_lab[te] = pred_bins(fit_bins(mu[tr], y[tr], pos[tr], cfg["bypos"]), mu[te], pos[te])
        q_new[te] = pred_bins(fit_bins(mu2[tr], y[tr], pos[tr], cfg["bypos"]), mu2[te], pos[te])
    meta = json.loads((ROOT / "research" / "experiments" / f"{eid}.json").read_text())
    pr = pd.read_parquet(ROOT / "artifacts" / "predictions" / f"{eid}.parquet")
    d = pr[pr.split == "test"].reset_index(drop=True)
    idx = pd.Series(np.arange(len(R)), index=R.event_id)
    ii = idx.reindex(d.event_id).to_numpy()
    assert np.isfinite(ii).all()
    ii = ii.astype(int)
    assert np.allclose(R.loc[ii, f"y_{stat}"].to_numpy(float), d.y.to_numpy(float))
    Qs = np.stack(d["q__structural"].to_numpy()); Qt = np.stack(d["q__tuned"].to_numpy())
    lv = meta["quantile_levels"]
    y_ = d.y.to_numpy(float)
    L = {"structural": qloss(y_, Qs, lv), "tuned_saved": qloss(y_, Qt, lv), "tuned_recomputed": qloss(y_, q_lab[ii], lv), "tuned_plus_context": qloss(y_, q_new[ii], lv)}
    cl = pd.to_datetime(d.event_time).dt.strftime("%Y-%m-%d").to_numpy()
    r = {"n": len(d), "means": {k: float(v.mean()) for k, v in L.items()}}
    r["tuned_recomputed_matches_saved_maxabs"] = float(np.nanmax(np.abs(q_lab[ii] - Qt)))
    r["structural_minus_tuned_plus_context"] = boot(L["structural"] - L["tuned_plus_context"], cl)
    r["tuned_plus_context_minus_tuned"] = boot(L["tuned_plus_context"] - L["tuned_recomputed"], cl)
    res[stat] = r
    print(stat, r["means"], r["structural_minus_tuned_plus_context"]["mean"], r["structural_minus_tuned_plus_context"]["lo"], r["structural_minus_tuned_plus_context"]["hi"], r["tuned_plus_context_minus_tuned"]["mean"], flush=True)
json.dump(res, open(ROOT / "labs/audit/phase3/nfl_strong_baseline.json", "w"), indent=1)
