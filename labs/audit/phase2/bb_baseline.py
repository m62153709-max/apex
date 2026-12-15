"""Are BB-E09..E15 baselines strong enough? `uv run python -m labs.audit.phase2.bb_baseline`

Auditor's stronger simple models, walk-forward like the lab (fit on earlier seasons only), same p_play and the same
distribution code, so only the point model differs:
  p_play : logistic regression on the SAME inputs as the lab's xgboost (spline-free, standardised).
  minutes: ordinary least squares on the lab's linear-baseline inputs plus five teammate-availability terms and status.
  stats  : the lab's shrunk rate times those minutes, with a Poisson GLM rate correction for vacated usage.
Written after the lab results were known; a robustness check, not a preregistered test."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from apex.metrics import quantile_crps_each
from labs.audit.stats import cluster_test
from labs.audit.phase2.b1_rescore import losses
from labs.basketball.phase2 import models as M, research as R
from labs.basketball.phase2.data import STATS
from labs.basketball.phase2.exp_player import MIN_LEVELS, one_row_per_player, uncond_quantiles

ABS = ["vac", "newvac", "pos_newvac", "vac_use", "newvac_use"]
STAT_ID = {"pts": "BB-E10", "reb": "BB-E11", "ast": "BB-E12", "fg3m": "BB-E13", "fg3a": "BB-E14"}
ALL = {**{"p_play": "BB-E09"}, **STAT_ID, "min": "BB-E15"}


def main():
    par = json.loads(M.PARAMS.read_text())
    f = R.frame_at(1)
    preds = {k: pd.read_parquet(f"artifacts/predictions/{v}.parquet") for k, v in ALL.items()}
    metas = {k: json.loads(Path(f"research/experiments/{v}.json").read_text()) for k, v in ALL.items()}
    new = {k: [] for k in ALL}
    for s in R.SEASONS_VAL + R.SEASONS_TEST:
        st_tr = f[(f.season >= 2019) & (f.season < s)]
        te = f[f.season == s].reset_index(drop=True)
        eid = (te.game_id.astype(str) + "_" + te.athlete_id.astype(str)).to_numpy()
        keep = one_row_per_player(te)
        logit = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
        logit.fit(st_tr[M.PPLAY].to_numpy(float), st_tr.played)
        lp = logit.predict_proba(te[M.PPLAY].to_numpy(float))[:, 1]
        lp = np.where(te.status.to_numpy() == 1, np.minimum(lp, 0.01), lp)
        new["p_play"].append(pd.DataFrame({"event_id": eid[keep], "p__strong": lp[keep]}))
        pp = M.p_play(M.fit_pplay(st_tr), te)  # the lab's shared participation model
        pl = f[(f.season >= 2015) & (f.season < s) & (f.played == 1)].reset_index(drop=True)
        cols = M.LINMIN + ABS + M.STATUS_ONEHOT

        def design(d):
            return np.column_stack([np.ones(len(d)), d[cols].to_numpy(float)])
        coef = np.linalg.lstsq(design(pl), pl["min"].to_numpy(float), rcond=None)[0]
        mtr, mte = np.clip(design(pl) @ coef, 1, 44), np.clip(design(te) @ coef, 1, 44)
        y_min = pl["min"].to_numpy(float)
        nodes = M.minute_nodes(M.fit_minutes_spread(mtr, y_min), mte)
        new["min"].append(pd.DataFrame({"event_id": eid[keep], "q__strong": list(uncond_quantiles(nodes[keep], pp[keep], MIN_LEVELS))}))
        for stat in STATS:
            d, k = par["rate"][stat]
            btr, bte = M.rate(pl, stat, d, k, par["prior"]), M.rate(te, stat, d, k, par["prior"])

            def x(data, base):
                return np.column_stack([data.newvac_use / 20.0, data.vac_use / 20.0, data.newvac / 30.0,
                                        np.log(base + 1e-3)])
            off = np.clip(btr * y_min, 0.02, None)
            y = pl[stat].to_numpy(float)
            glm = PoissonRegressor(alpha=1e-6, max_iter=500).fit(x(pl, btr), y / off, sample_weight=off)
            rtr, rte = btr * glm.predict(x(pl, btr)), bte * glm.predict(x(te, bte))
            p = M.pmf(rte[keep], nodes[keep], M.fit_size(y, rtr * y_min), M.KMAX[stat])
            new[stat].append(pd.DataFrame({"event_id": eid[keep], "pmf__strong": list(M.unconditional(p, pp[keep]).astype(np.float32))}))
        print(s, "done", flush=True)

    out = {}
    for k, eid_ in ALL.items():
        d = preds[k].merge(pd.concat(new[k]), on="event_id", how="left", validate="1:1")
        prim = metas[k]["primary"]
        meta = metas[k]
        for split, g in d.groupby("split"):
            ls, lp_, lb = (losses(meta, g, n) for n in ("strong", prim, meta["baseline"]))
            day = pd.to_datetime(g.event_time, utc=True).dt.strftime("%Y-%m-%d")
            r = {"baseline": float(lb.mean()), "strong": float(ls.mean()), "primary": float(lp_.mean()),
                 "primary_minus_strong": cluster_test(lp_ - ls, day, n_boot=4000),
                 "primary_minus_lab_baseline": float((lp_ - lb).mean())}
            if "boost_no_absence" in d.columns.str.replace("^(pmf|q)__", "", regex=True).tolist():
                la = losses(meta, g, "boost_no_absence")
                r["primary_minus_no_absence"] = cluster_test(lp_ - la, day, n_boot=4000)
                r["no_absence_minus_lab_baseline"] = float((la - lb).mean())
            out.setdefault(eid_, {})[split] = r
        t = out[eid_]["test"]
        c = t["primary_minus_strong"]
        print(f"{eid_} test base={t['baseline']:.5f} strong={t['strong']:.5f} prim={t['primary']:.5f} "
              f"prim-strong={c['mean']:+.5f} [{c['lo']:+.5f},{c['hi']:+.5f}] "
              f"no_abs-base={t.get('no_absence_minus_lab_baseline')}", flush=True)
    Path("labs/audit/phase2/bb_baseline.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
