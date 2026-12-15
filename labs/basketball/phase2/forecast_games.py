"""Game records for the prospective plugin."""
import json

import numpy as np
import pandas as pd
from scipy.stats import norm

from labs.basketball import common as C
from labs.basketball.exp_ncaam import FULL as NCAAM_FULL
from labs.basketball.phase2 import audit, data as D, game_models as GM, models as M, pipeline as P, roster as RO
from labs.basketball.phase2.data import OUT
from labs.basketball.phase2.exp_player import MIN_GBM

Z = 1.6449
WINDOW = {"nba": 72, "ncaam": 48}


def _fit(train, feats, target, binary):
    x = train[feats].to_numpy(float)
    if binary:
        return C.logit().fit(x, train[target].to_numpy(int)), None
    y = train[target].to_numpy(float)
    m = C.ridge().fit(x, y)
    return m, float(np.sqrt(np.mean((y - m.predict(x)) ** 2)))


def _upcoming(g, sport, now):
    end = pd.Timestamp(now) + pd.Timedelta(hours=WINDOW[sport])
    u = g[~g.completed & g.eligible & (g.tip > pd.Timestamp(now) + pd.Timedelta(minutes=10)) & (g.tip < end)]
    if "time_valid" in u:
        u = u[u.time_valid.fillna(True).astype(bool)]
    return u


def _record(sport, row, now, model, exp, p, mu, msd, tot, tsd, alt, factors, completeness, missing, limits):
    return {"event_id": f"{sport}-{int(row.game_id)}", "sport": sport, "kind": "game", "lab": "basketball",
            "event_start": row.tip.isoformat(),
            "description": f"{row.away_display_name} at {row.home_display_name}" + (" (neutral site)" if row.neutral else ""),
            "model_version": model, "experiment_id": exp, "information_cutoff": now.isoformat(),
            "distribution": {"p_home": round(p, 4), "margin_mean": round(mu, 2), "margin_sd": round(msd, 2),
                             "margin_q05": round(mu - Z * msd, 2), "margin_q95": round(mu + Z * msd, 2),
                             "total_mean": round(tot, 2), "total_sd": round(tsd, 2)},
            "assumptions": ["Gaussian margin and total", "Schedule and venue as listed by ESPN at snapshot"],
            "missing_information": missing, "limitations": limits,
            "factors": {"top_logit_contributions": factors, "alternative_p_home": alt},
            "data_completeness": completeness}


def _contrib(model, row, feats, top=5):
    sc, lr = model.steps[0][1], model.steps[-1][1]
    c = lr.coef_[0] * (row[feats].to_numpy(float) - sc.mean_) / sc.scale_
    return [{"feature": feats[i], "value": round(float(row[feats[i]]), 3), "logit_contribution": round(float(c[i]), 3)}
            for i in np.argsort(-np.abs(c))[:top]]


def add_roster(g, games, players, status):
    """Roster-aware strength of BB-E17/E18: cached research p_play/minutes for backtest games, models fitted on all
    completed rows for later and upcoming games."""
    par = json.loads(M.PARAMS.read_text())
    f = P.frame(games, players, status, first_season=2015)
    rows = pd.read_parquet(OUT / "research_rows.parquet")
    rows = rows[rows.h == 1][["game_id", "team_id", "athlete_id", "p_play", "mhat"]]
    new = f[(f.season >= 2019) & ~f.game_id.isin(set(rows.game_id))].reset_index(drop=True)
    if len(new):
        tr = f[f.game_id.isin(set(games.game_id[games.completed]))]
        pl = tr[tr.played == 1]
        gbm = M.reg(**MIN_GBM).fit(pl[M.MINF], pl["min"])
        add = new[["game_id", "team_id", "athlete_id"]].assign(
            p_play=M.p_play(M.fit_pplay(tr[tr.season >= 2019]), new), mhat=np.clip(gbm.predict(new[M.MINF]), 1, 44))
        rows = pd.concat([rows, add], ignore_index=True)
    tf = RO.team_features(f[f.season >= 2019], rows, RO.wowy_values(players, games), par)
    return RO.attach(g, tf, RO.ROSTER_WOWY)


def nba(games, players, inj, info, now, model):
    status = P.status_for(inj, games, 1, live_as_of=now)
    g = GM.nba_frame(GM.nba_base(games, players, status))
    g = add_roster(g, games, players, status)
    d = g[g.completed]
    feats = C.FULL + RO.ROSTER_WOWY + ["inj_diff"]
    inj_feats = C.FULL + ["inj_diff"]
    win, _ = _fit(d[d.season >= 2019], feats, "home_win", True)          # BB-E17 primary
    rm, rsd = _fit(d[d.season >= 2019], feats, "margin", False)          # BB-E18 primary
    simple, _ = _fit(d[d.season >= 2020], inj_feats, "home_win", True)   # BB-E08 specification
    noinj, _ = _fit(d[d.season >= 2006], C.FULL, "home_win", True)       # BB-E01 specification
    tm, tsd = _fit(d[d.season >= 2006], C.TOTAL_FEATURES, "total", False)  # BB-E03
    out = []
    for _, row in _upcoming(g, "nba", now).iterrows():
        x = row[feats].to_numpy(float)[None, :]
        x0 = row[C.FULL].to_numpy(float)[None, :]
        p = float(win.predict_proba(x)[0, 1])
        p0 = float(noinj.predict_proba(x0)[0, 1])
        mu = float(rm.predict(x)[0])
        p1 = float(simple.predict_proba(row[inj_feats].to_numpy(float)[None, :])[0, 1])
        covered = bool(row.inj_has_h) and bool(row.inj_has_a)
        comp = (f"Results through {d.tip.max():%Y-%m-%dT%H:%MZ} tip-offs; official injury report "
                f"{info.get('official_pdf_utc') or info.get('latest_report_utc')}; both teams covered: {covered}.")
        out.append(_record("nba", row, now, model, "BB-E17", p, mu, rsd,
                           float(tm.predict(row[C.TOTAL_FEATURES].to_numpy(float)[None, :])[0]), tsd,
                           {"logit_full_no_injury_BB-E01": round(p0, 4), "logit_injury_BB-E08": round(p1, 4),
                            "margin_implied": round(float(norm.cdf(mu / rsd)), 4)},
                           _contrib(win, row, feats), comp,
                           ["confirmed starting lineups", "injury-report changes after the cutoff"],
                           [f"Component audit status at forecast time: {audit.text(['BB-E17', 'BB-E18', 'BB-E03'])}; "
                            "roster-aware models are Replicated only on previously seen seasons",
                            f"Backtested with the injury report 1h before tip; applied "
                            f"{(row.tip - pd.Timestamp(now)).total_seconds() / 3600:.0f}h ahead (not validated at this horizon)",
                            "Injury snapshot " + json.dumps(info.get("snapshot")), "Research forecast, not betting advice"]))
    return out


def ncaam(games, now, model):
    g = GM.ncaam_current(games)
    d = g[g.completed & g.eligible & (g.season >= C.NCAAM_SPLIT["train"][0])]
    g["neutral_i"] = g.neutral.astype(int)
    d = d.assign(neutral_i=d.neutral.astype(int))
    total_feats = ["eff_total", "eff_pace", "neutral_i", "playoff"]
    win, _ = _fit(d, NCAAM_FULL, "home_win", True)
    elo, _ = _fit(d, ["elo_diff", "home_court"], "home_win", True)
    mm, msd = _fit(d, NCAAM_FULL, "margin", False)
    tm, tsd = _fit(d, total_feats, "total", False)
    out = []
    for _, row in _upcoming(g, "ncaam", now).iterrows():
        x = row[NCAAM_FULL].to_numpy(float)[None, :]
        out.append(_record("ncaam", row, now, model, "BB-E06", float(win.predict_proba(x)[0, 1]),
                           float(mm.predict(x)[0]), msd, float(tm.predict(row[total_feats].to_numpy(float)[None, :])[0]), tsd,
                           {"elo_mov": round(float(elo.predict_proba(row[["elo_diff", "home_court"]].to_numpy(float)[None, :])[0, 1]), 4)},
                           _contrib(win, row, NCAAM_FULL),
                           f"Results through {d.tip.max():%Y-%m-%dT%H:%MZ} tip-offs.",
                           ["injuries and lineups (no official NCAAM report)", "roster turnover / transfers"],
                           [f"Component audit status at forecast time: {audit.text(['BB-E06', 'BB-E07'])}", "Research forecast, not betting advice"]))
    return out
