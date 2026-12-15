"""NBA player records for the prospective plugin: per target, the validation-selected model of BB-E09..E16."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from labs.basketball.phase2 import audit, data as D, joint as J, learners as L, models as M, pipeline as P
from labs.basketball.phase2.data import OUT
from labs.basketball.phase2.exp_player import MIN_GBM, RATE_GBM, one_row_per_player

LEVELS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
QK = ["q05", "q10", "q25", "q50", "q75", "q90", "q95"]
MAX_RECORDS = 200
WINDOW_HOURS = 36
EXPERIMENT = {"pts": "BB-E10", "reb": "BB-E11", "ast": "BB-E12", "fg3m": "BB-E13", "fg3a": "BB-E14",
              "min": "BB-E15", "pra": "BB-E16", "p_play": "BB-E09"}


def _summ(pmf):
    k = np.arange(pmf.shape[1])
    q = M.pmf_quantiles(pmf, LEVELS)
    return [{"mean": round(float(p @ k), 2), **{n: float(v) for n, v in zip(QK, row)}} for p, row in zip(pmf, q)]


def fit_predict(f, done_ids, up_ids, choice):
    """Fit on completed rows of `f` with the validation-selected models (choose.py) and predict the upcoming rows.
    Mirrors exp_player.season_fit: baseline/GLM rates go with linear minutes, boosted rates with boosted minutes."""
    par = json.loads(M.PARAMS.read_text())
    tr = f[f.game_id.isin(done_ids)]
    te = f[f.game_id.isin(up_ids)].reset_index(drop=True)
    if te.empty:
        return None
    pl = tr[(tr.played == 1) & (tr.season >= 2015)].reset_index(drop=True)
    st_rows = tr[tr.season >= 2019]
    if choice["p_play"] == "xgb":
        pp = M.p_play(M.fit_pplay(st_rows), te)
    else:
        lc = M.STATUS_ONEHOT + ["submitted", "share3", "share10", "miss"]
        logit = LogisticRegression(C=1.0, max_iter=2000).fit(st_rows[lc].to_numpy(float), st_rows.played)
        pp = logit.predict_proba(te[lc].to_numpy(float))[:, 1]
    y_min = pl["min"].to_numpy(float)
    lin = M.fit_linear_minutes(pl)
    gbm = M.reg(**MIN_GBM).fit(pl[M.MINF], y_min)
    mhat = {"lin": M.linear_minutes(lin, te), "gbm": np.clip(gbm.predict(te[M.MINF]), 1, 44)}
    fitted = {"lin": M.linear_minutes(lin, pl), "gbm": gbm.predict(pl[M.MINF])}
    nodes = {k: M.minute_nodes(M.fit_minutes_spread(fitted[k], y_min), mhat[k]) for k in mhat}
    pl["mhat"], te["mhat"] = fitted["gbm"], mhat["gbm"]
    ex_tr, ex_te = L.rate_features(pl, par), L.rate_features(te, par)
    x_tr, x_te = pd.concat([pl, ex_tr], axis=1), pd.concat([te, ex_te], axis=1)
    cols = L.boost_cols(ex_tr.columns)

    def boost(st, b_tr, b_te):
        m = L.fit_boost(x_tr[cols], pl[st].to_numpy(float), b_tr, y_min, **RATE_GBM)
        r_te = L.boost_rate(m, x_te[cols], b_te)
        return r_te, M.fit_size(pl[st].to_numpy(float), L.boost_rate(m, x_tr[cols], b_tr) * y_min)

    pmfs, boosted = {}, {}
    for st in D.STATS:
        d, k = par["rate"][st]
        y = pl[st].to_numpy(float)
        b_tr, b_te = M.rate(pl, st, d, k, par["prior"]), M.rate(te, st, d, k, par["prior"])
        kind = choice["stats"][st]
        if kind == "minutes_rate_boost" or (st in J.PARTS and choice["pra"] != "independent"):
            boosted[st] = boost(st, b_tr, b_te)
        if kind == "quantile_boost":
            pmfs[st] = L.quantile_pmf(L.fit_quantile(x_tr[cols], pl[st]), x_te[cols], M.KMAX[st])
        elif kind == "minutes_rate_boost":
            pmfs[st] = M.pmf(boosted[st][0], nodes["gbm"], boosted[st][1], M.KMAX[st])
        else:
            if kind == "glm_hier_opp":
                m = L.fit_glm(pl, y, y_min, st, par)
                r_te, r_tr = L.glm_rate(m, te, st, par), L.glm_rate(m, pl, st, par)
            else:
                r_te, r_tr = b_te, b_tr
            pmfs[st] = M.pmf(r_te, nodes["lin"], M.fit_size(y, r_tr * y_min), M.KMAX[st])

    base_tr = {st: M.rate(pl, st, *par["rate"][st], par["prior"]) for st in J.PARTS}
    rates = {st: boosted[st][0] for st in J.PARTS if st in boosted}
    sizes = {st: boosted[st][1] for st in J.PARTS if st in boosted}
    pra_tr = (pl.pts + pl.reb + pl.ast).to_numpy(float)
    if choice["pra"] == "independent":
        pmfs["pra"] = J.convolve_marginals([pmfs[st] for st in J.PARTS])
    elif choice["pra"] == "direct_total_nb":
        dsize = M.fit_size(pra_tr, sum(base_tr.values()) * y_min)
        pmfs["pra"] = M.pmf(sum(rates.values()), nodes["gbm"], dsize, M.KMAX["pra"], chunk=2000)
    else:
        shape = np.inf
        if choice["pra"] == "shared_minutes_gamma":
            shape, _ = J.fit_shape(pra_tr, base_tr, y_min, sizes)
        pmfs["pra"] = J.joint_pmf(rates, nodes["gbm"], sizes, shape)

    levels = (np.arange(M.NODES) + 0.5) / M.NODES
    if choice["min"] == "quantile_boost":
        q = np.sort(np.clip(L.fit_quantile(x_tr[M.MINF], y_min).predict(x_te[M.MINF]), 0.3, 58), axis=1)
        min_nodes = np.stack([np.interp(levels, L.QLV, row) for row in q])
    else:
        min_nodes = nodes["gbm" if choice["min"] == "minutes_boost" else "lin"]
    return te, pp, min_nodes, pmfs


def horizon_note(tip, now):
    h = (tip - pd.Timestamp(now)).total_seconds() / 3600
    return (f"HORIZON MISMATCH: models were trained and tested on the injury report 1 hour before tip; this forecast is "
            f"{h:.0f} hours ahead (team report submission was 97-99% at 1h vs 74-78% at 24h), so p_play and minutes are "
            f"not validated at this horizon" if h > 2 else "Injury-report horizon within 2h of tip, matching the 1h backtest")


def nba(games, players, inj, info, now, model):
    choice = json.loads((OUT / "player_choice.json").read_text())
    tnow = pd.Timestamp(now)
    up = games[~games.completed & (games.status_type_name == "STATUS_SCHEDULED")
               & (games.tip > tnow + pd.Timedelta(minutes=10)) & (games.tip < tnow + pd.Timedelta(hours=WINDOW_HOURS))]
    if up.empty:
        return []
    f = P.frame(games, players, P.status_for(inj, games, 1, live_as_of=now), first_season=2015)
    res = fit_predict(f, set(games.game_id[games.completed]), set(up.game_id), choice)
    if res is None:
        return []
    te, pp, nodes, pmfs = res
    dists = {s: _summ(v) for s, v in pmfs.items()}
    mq = np.quantile(nodes, LEVELS, axis=1).T
    mhat = te.mhat.to_numpy(float)
    one = one_row_per_player(te)
    keep = [i for i in np.argsort(-(pp * mhat)) if pp[i] > 0.05 and one[i]][:MAX_RECORDS]
    meta = games.set_index("game_id")
    names = players.drop_duplicates("athlete_id", keep="last").set_index("athlete_id").athlete_display_name
    status_name = {0: "not listed", 1: "Out", 2: "Doubtful", 3: "Questionable", 4: "Probable", 5: "Available"}
    report = info.get("official_pdf_utc") or info.get("latest_report_utc")
    comp = {k: v for k, v in EXPERIMENT.items()}
    audits = audit.label(sorted(set(comp.values())))
    lim_audit = ("Component audit status read from research/audits at forecast time: "
                 + "; ".join(f"{k} {v} ({audits[v]})" for k, v in comp.items())
                 + ". Components audited Inconclusive (points, assists, pts+reb+ast) have no demonstrated gain over the "
                   "baseline; the roster-aware team models are Replicated only on previously seen seasons")
    snap = info.get("snapshot", {})
    out = []
    for i in keep:
        r = te.iloc[i]
        g = meta.loc[r.game_id]
        side, opp = ("home", "away") if r.home else ("away", "home")
        dist = {"p_play": round(float(pp[i]), 4)}
        for s in D.STATS + ["pra"]:
            dist[s] = dists[s][i]
        dist["min"] = {"mean": round(float(nodes[i].mean()), 2), **{n: round(float(v), 1) for n, v in zip(QK, mq[i])}}
        out.append({"event_id": f"nba-{int(r.game_id)}:p{int(r.athlete_id)}", "sport": "nba", "kind": "player",
                    "lab": "basketball", "event_start": g.tip.isoformat(),
                    "description": f"{names[r.athlete_id]} ({g[side + '_display_name']}) vs {g[opp + '_display_name']}",
                    "model_version": model, "experiment_id": EXPERIMENT["pts"], "information_cutoff": now.isoformat(),
                    "distribution": dist,
                    "assumptions": ["Stat quantiles are conditional on playing; p_play is separate",
                                    "Models selected on 2023-2024 validation: " + ", ".join(
                                        f"{t}={v}" for t, v in {**choice["stats"], "min": choice["min"],
                                                                "pra": choice["pra"], "p_play": choice["p_play"]}.items())],
                    "missing_information": ["confirmed starting lineups", "minute restrictions",
                                            "report changes after cutoff"],
                    "limitations": [lim_audit, horizon_note(g.tip, now),
                                    "Research forecast, not betting advice"],
                    "factors": {"injury_status": status_name[int(r.status)], "team_report_submitted": bool(r.submitted),
                                "projected_minutes": round(float(mhat[i]), 1),
                                "component_experiments": comp, "component_audit_status": audits,
                                "hours_to_tip": round((g.tip - pd.Timestamp(now)).total_seconds() / 3600, 1),
                                "validated_horizon_hours": 1, "horizon_matched": bool(
                                    (g.tip - pd.Timestamp(now)) <= pd.Timedelta(hours=2)),
                                "injury_snapshot": snap,
                                "teammate_new_vacated_minutes": round(float(r.newvac), 1)},
                    "data_completeness": f"Results through {games.tip[games.completed].max():%Y-%m-%dT%H:%MZ} tip-offs; "
                                         f"official injury report published {report}."})
    return out
