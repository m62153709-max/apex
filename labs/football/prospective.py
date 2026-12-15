"""NFL plugin for `python -m apex.daily` (contract in research/PROTOCOL_PHASE2.md).

Game models (nfl-v2.0): p_home from logit_full (NFL-E02, audit Replicated); margin and total from the ridge models
(NFL-E05/E06, audit Validated). Coefficients are fit on seasons < 2026, as in the tested walk-forward procedure;
team and QB state include every completed game in the refreshed files. gbm, Elo and QB-Elo are recorded as
alternatives only. Player models come from labs/football/phase2/forecast_players.py.
"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from apex import experiment
from apex.data import fetch
from labs.football import features as F
from labs.football.games import FULL, TOTAL, build, xgb

HERE = Path(__file__).resolve().parent
ET = ZoneInfo("America/New_York")
VERSION = "nfl-v2.0"
SEASON = 2026
HORIZON = timedelta(days=8)
NOTES = []                      # refresh failures, reported in data_completeness


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H")


def refreshed(tag, name):
    """Download a new dated copy (raw files are immutable); fall back to the newest copy already held."""
    stem, ext = name.rsplit(".", 1)
    try:
        return fetch(f"{F.BASE}{tag}/{name}", f"refresh/{stem}_{stamp()}.{ext}", "nfl",
                     f"nflverse-data {tag} (refresh)", F.LIC)
    except Exception as e:
        held = sorted((F.path.__globals__["fetch"].__globals__["RAW"] / "nfl" / "refresh").glob(f"{stem}_*.{ext}"))
        NOTES.append(f"refresh of {name} failed ({type(e).__name__}); used an older copy")
        if held:
            return held[-1]
        return None


def use_refreshed():
    """Point labs.football.features at today's copies of the current-season files (this process only)."""
    original = F.path
    live = {"games.csv": "schedules", f"play_by_play_{SEASON}.parquet": "pbp",
            f"stats_player_week_{SEASON}.parquet": "stats_player"}
    got = {name: refreshed(tag, name) for name, tag in live.items()}
    F.path = lambda tag, name: got.get(name) or original(tag, name)


def kickoff(x):
    return datetime.fromisoformat(f"{x.gameday}T{x.gametime}").replace(tzinfo=ET).astimezone(timezone.utc)


def injury_report():
    """Latest 2026 injury report rows (nflverse). Returns {(week, gsis_id): report_status}."""
    p = refreshed("injuries", f"injuries_{SEASON}.parquet")
    if p is None:
        return {}
    d = pd.read_parquet(p, columns=["week", "gsis_id", "report_status"]).dropna()
    return {(int(r.week), r.gsis_id): r.report_status for r in d.itertuples()}


def fit_predict(d, cols, target, train, make, proba=False):
    X = d[cols].to_numpy(float)
    sc = StandardScaler().fit(X[train])
    mod = make().fit(sc.transform(X[train]), target[train])
    Z = sc.transform(X)
    return mod.predict_proba(Z)[:, 1] if proba else mod.predict(Z)


def state():
    """Refreshed inputs plus model outputs for every scheduled game."""
    use_refreshed()
    cfg = json.loads((HERE / "config.json").read_text())
    g = F.load_games()
    agg = F.load_pbp_agg()
    d, T, qbv, ratings = build(cfg, g, agg)
    d["kick"] = [kickoff(x) for x in d.itertuples()]
    train = ((d.season < SEASON) & d.result.notna()).to_numpy()
    margin = d.result.fillna(0).to_numpy(float)
    y = (margin > 0).astype(int)
    ok = train & (margin != 0)
    d["p_logit"] = fit_predict(d, FULL, y, ok, lambda: LogisticRegression(C=cfg["C"], max_iter=5000), True)
    d["p_gbm"] = fit_predict(d, FULL, y, ok, xgb(cfg["gbm"]), True)
    d["p_elo"] = 1 / (1 + 10 ** (-F.elo_run(d, **cfg["elo"])[0] / 400))
    d["p_elo_qb"] = 1 / (1 + 10 ** (-F.elo_run(d, **cfg["elo"], qb_c=cfg["qb_c"],
                                                qb_delta=d.d_qbd.to_numpy())[0] / 400))
    d["mu"] = fit_predict(d, FULL, margin, train, lambda: Ridge(alpha=cfg["ridge_alpha"]))
    base_total = 2 * d.lg_pts.to_numpy(float)
    d["tmu"] = base_total + fit_predict(d, TOTAL, d.total.fillna(0).to_numpy(float) - base_total, train,
                                        lambda: Ridge(alpha=cfg["total_alpha"]))
    sd = {}
    for k, eid, col in (("m", "NFL-E05", "sigma__ridge_margin"), ("t", "NFL-E06", "sigma__ridge_total")):
        e = experiment.load(eid)[1]
        sd[k] = float(e[e.season == SEASON][col].iloc[0])
    return d, T, sd, agg


def upcoming(d, now):
    return d[d.result.isna() & (d.season == SEASON) & (d.kick > now + timedelta(minutes=5)) & (d.kick <= now + HORIZON)]


def currency(d, agg, now):
    done = d[d.result.notna()]
    cur = done[done.season == SEASON]
    overdue = d[d.result.isna() & (d.season == SEASON) & (d.kick < now - timedelta(hours=4))]
    live = d[d.result.isna() & (d.kick <= now) & (d.kick >= now - timedelta(hours=4))]
    teams = set(F.CITY)
    nopbp = [i for i in cur.game_id if not any((i, t) in agg[0] for t in teams)]
    s = (f"{len(cur)} completed {SEASON} games; latest kicked off {max(done.kick):%Y-%m-%d %H:%M} UTC. "
         f"Results missing for finished games: {list(overdue.game_id) or 'none'}. Play-by-play missing: "
         f"{nopbp or 'none'}. In progress and excluded: {list(live.game_id) or 'none'}. Observed temperature "
         f"present for {int(cur.temp.notna().sum())} of the {SEASON} games. Files retrieved {now:%Y-%m-%dT%HZ}.")
    return s + ("" if not NOTES else " " + "; ".join(NOTES) + ".")


def game_records(d, T, sd, agg, inj, now):
    from labs.football.phase2 import forecast_players as FP
    out = []
    cur = currency(d, agg, now)
    fut = upcoming(d, now)
    gap = FP.games_without_stats(d, refreshed("snap_counts", f"snap_counts_new_{SEASON}.parquet"),
                                 refreshed("stats_player", f"stats_player_week_{SEASON}.parquet"))
    if gap:
        cur += (" Completed games with a result but no snap counts or stat lines (player-level information stale): "
                + ", ".join(f"{g} ({'/'.join(t)})" for g, t in gap.items()) + ".")
    qnote = FP.qb_note(d, set(fut.game_id))
    audit = ", ".join(f"{e} {FP.audit_status(e)}" for e in ("NFL-E02", "NFL-E05", "NFL-E06"))
    for x in fut.itertuples():
        flags = []
        for side in ("home", "away"):
            tm, qid, name = getattr(x, f"{side}_team"), getattr(x, f"{side}_qb_id"), getattr(x, f"{side}_qb_name")
            if isinstance(qid, str):
                if T[tm]["last_qb"] != qid:
                    flags.append(f"{tm} listed QB {name} did not start the team's last completed game")
                if inj.get((x.week, qid)) in ("Out", "Doubtful"):
                    flags.append(f"{tm} listed QB {name} is {inj[(x.week, qid)]} on the week {x.week} injury report")
        pending = [t for t in (x.home_team, x.away_team)
                   if ((d.season == SEASON) & d.result.isna() & (d.kick < x.kick)
                       & ((d.home_team == t) | (d.away_team == t))).any()]
        missing = ["injuries and inactives (not used by the game models)",
                   "forecast weather (neutral values: outdoor wind 8 mph, 60F)",
                   "confirmed starting QBs (taken from the nflverse schedule file)", *flags]
        if pending:
            missing.append(f"results of earlier unfinished games for {', '.join(pending)}")
        out.append({
            "kind": "game", "lab": "football", "event_id": x.game_id, "sport": "nfl", "event_start": x.kick.isoformat(),
            "description": f"{x.away_team} at {x.home_team}, {SEASON} week {x.week}", "model_version": VERSION,
            "experiment_id": "NFL-E02", "information_cutoff": now.isoformat(),
            "distribution": {"p_home": round(float(x.p_logit), 4), "margin_mean": round(float(x.mu), 2),
                             "margin_sd": round(sd["m"], 2), "margin_q05": round(float(x.mu - 1.645 * sd["m"]), 2),
                             "margin_q95": round(float(x.mu + 1.645 * sd["m"]), 2),
                             "total_mean": round(float(x.tmu), 2), "total_sd": round(sd["t"], 2)},
            "assumptions": ["p_home from logit_full; margin and total from ridge models; Gaussian spread",
                            "listed starting QBs play", "retractable roofs with blank status are closed"],
            "missing_information": missing,
            "limitations": [f"audit status from research/audits: {audit} (E02 p_home, E05 margin, E06 total)", qnote,
                            "p_home and margin_mean come from different models and can disagree slightly",
                            "the closing market was a better predictor than these models in the backtest",
                            "research forecast, not betting advice"],
            "factors": {"elo_diff_with_home": round(float(x.elo * 100), 1), "qb_value_diff": round(float(x.d_qb), 4),
                        "rest_diff_days": float(x.rest), "travel_1000km": round(float(x.travel), 2),
                        "home_qb": x.home_qb_name if isinstance(x.home_qb_name, str) else None,
                        "away_qb": x.away_qb_name if isinstance(x.away_qb_name, str) else None,
                        "alternative_p_home": {"gbm": round(float(x.p_gbm), 4), "elo": round(float(x.p_elo), 4),
                                               "elo_qb": round(float(x.p_elo_qb), 4)}},
            "data_completeness": cur})
    return out


def forecasts():
    now = datetime.now(timezone.utc)
    d, T, sd, agg = state()
    inj = injury_report()
    out = game_records(d, T, sd, agg, inj, now)
    try:
        from labs.football.phase2 import forecast_players
    except ImportError:
        return out
    return out + forecast_players.records(d, now, currency(d, agg, now))


def outcomes(pending):
    from labs.football.phase2 import forecast_players
    return forecast_players.outcomes(pending, refreshed)
