"""Record prospective forecasts for games that have not started (first forecast per model_version stands).

Run after `refresh` + `build` + `nba_features`. Models are those of BB-E01/E02/E03 (NBA) and BB-E06/E07
(NCAAM), fitted on every completed game available now. Injuries are NOT modelled."""
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.linear_model import RidgeCV
from apex import ledger
from labs.basketball import common as C
from labs.basketball.exp_ncaam import frame as ncaam_frame, FULL as NCAAM_FULL
from labs.basketball.refresh import events

Q05 = 1.6449
WINDOW_END = {"nba": "2026-12-16T12:00Z", "ncaam": "2026-12-16T12:00Z"}


def upcoming(g, sport, now):
    ev = events(sport)
    ev = ev[(ev.state == "pre") & ev.time_valid & (ev.status == "STATUS_SCHEDULED")
            & (ev.tip > now + pd.Timedelta(minutes=20)) & (ev.tip < pd.Timestamp(WINDOW_END[sport]))]
    u = g[~g.completed & g.eligible].merge(ev[["game_id", "tip", "snapshot"]].rename(columns={"tip": "live_tip"}), on="game_id")
    return u, ev


def fit(g, features, target, binary, first):
    d = g[g.completed & g.eligible & (g.season >= first)]
    if binary:
        return C.logit().fit(d[features].to_numpy(float), d[target].to_numpy(int)), None, len(d)
    m = C.ridge().fit(d[features].to_numpy(float), d[target].to_numpy(float))
    sd = float(np.sqrt(np.mean((d[target].to_numpy(float) - m.predict(d[features].to_numpy(float))) ** 2)))
    return m, sd, len(d)


def factor_list(model, row, features, top=5):
    """Largest contributions (standardised value x coefficient) to the win-probability logit."""
    scaler, lr = model.steps[0][1], model.steps[-1][1]
    contrib = lr.coef_[0] * (row[features].to_numpy(float) - scaler.mean_) / scaler.scale_
    order = np.argsort(-np.abs(contrib))[:top]
    return [{"feature": features[i], "value": round(float(row[features[i]]), 3), "logit_contribution": round(float(contrib[i]), 3)}
            for i in order]


def run(sport):
    now = datetime.now(timezone.utc)
    if sport == "nba":
        g, feats, eid = C.nba_model_frame(None), C.FULL, "BB-E01"
        total_feats, first = C.TOTAL_FEATURES, C.NBA_SPLIT["train"][0]
    else:
        g, feats, eid = ncaam_frame(None), NCAAM_FULL, "BB-E06"
        total_feats, first = ["eff_total", "eff_pace", "neutral_i", "playoff"], C.NCAAM_SPLIT["train"][0]
        g["neutral_i"] = g.neutral.astype(int)
    g["home_win"] = (g.margin > 0).astype(int)
    u, ev = upcoming(g, sport, pd.Timestamp(now))
    win, _, n = fit(g, feats, "home_win", True, first)
    mm, msd, _ = fit(g, feats, "margin", False, first)
    tm, tsd, _ = fit(g, total_feats, "total", False, first)
    done = g[g.completed]
    last_result = done.tip.max()
    live = events(sport)
    pending = int(((live.state != "pre") & ~live.completed).sum())
    n_rec = 0
    for _, row in u.sort_values("live_tip").iterrows():
        x = row[feats].to_numpy(float)[None, :]
        p = float(win.predict_proba(x)[0, 1])
        mu = float(mm.predict(x)[0])
        total = float(tm.predict(row[total_feats].to_numpy(float)[None, :])[0])
        completeness = (f"Final scores through {last_result:%Y-%m-%dT%H:%MZ} tip-offs (release files + ESPN scoreboard); "
                        f"{pending} game(s) in progress at snapshot time excluded. Injuries, rest decisions and lineups NOT modelled.")
        if sport == "nba":
            completeness += " Player box scores (availability proxy) run through 2026-12-12."
        ledger.record({
            "event_id": f"{sport}-{int(row.game_id)}", "sport": sport,
            "event_start": row.live_tip.isoformat(),
            "description": f"{row.away_display_name} at {row.home_display_name}" + (" (neutral site)" if row.neutral else ""),
            "model_version": f"basketball-{sport}-logit+ridge-v1", "experiment_id": eid,
            "information_cutoff": now.isoformat(),
            "distribution": {"p_home": round(p, 4), "margin_mean": round(mu, 2), "margin_sd": round(msd, 2),
                             "margin_q05": round(mu - Q05 * msd, 2), "margin_q95": round(mu + Q05 * msd, 2),
                             "total_mean": round(total, 2), "total_sd": round(tsd, 2),
                             "p_home_implied_by_margin": round(float(norm.cdf(mu / msd)), 4)},
            "assumptions": ["Gaussian margin and total", "Schedule and venue as listed by ESPN at snapshot",
                            f"Models fitted on {n} completed games"],
            "missing_information": ["injury report / lineups", "rest and load-management decisions", "trades/roster news"],
            "limitations": ["Research forecast, not betting advice", "Status of underlying experiments: Preliminary, unaudited"],
            "factors": factor_list(win, row, feats),
            "data_completeness": completeness})
        n_rec += 1
    print(sport, "eligible upcoming games", len(u), "recorded/confirmed", n_rec)


if __name__ == "__main__":
    for s in ("nba", "ncaam"):
        run(s)
    print("ledger records verified:", ledger.verify())
