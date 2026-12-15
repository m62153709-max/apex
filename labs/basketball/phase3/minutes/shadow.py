"""Shadow-mode production module for the BB-E19 participation model (audit: Replicated as a FEATURE-ENGINEERING gain;
the empirical-Bayes hierarchy alone is below its minimum). Never replaces the Phase II p_play; recorded beside it under
its own model_version. Never writes the ledger.

    shadow_player_p_play(games, players, inj, info, now, f=None, phase2=None) -> {event_id: {...}}

event_id is the plugin's `nba-{game_id}:p{athlete_id}`. Each value:
  p_play_v3 (float or None), p_play_phase2 (float or None), fallback (bool), fallback_reason (str|None), model_version,
  snapshot (injury snapshot file + retrieved_at + official pdf time), limitations (list of strings incl. horizon mismatch and
  audit status read from research/audits/BB-E19.json at forecast time), claim, hours_to_tip.
Fallback: if ANY model feature of a row is missing/non-finite, or anything raises, p_play_v3 is None, fallback=True and the
Phase II probability is the one to use (the record says so)."""
import json
import time

import numpy as np
import pandas as pd
import xgboost as xgb

from apex import SEED
from labs.basketball.phase2 import audit, models as M, pipeline as P
from labs.basketball.phase2.forecast_players_v21 import horizon_note, WINDOW_HOURS
from labs.basketball.phase3.minutes import data as D, features as FE, play as PL
from labs.basketball.phase3.minutes.play_val2 import gbm, cap

MODEL_VERSION = "nba-v3.0-pplay-shadow"
CFG = {"n_estimators": 900, "max_depth": 7, "learning_rate": 0.02}      # frozen (play_oof.py CLI: 900 7 0.02)
CLAIM = ("Shadow candidate. Audited gain (BB-E19, previously examined seasons) is a feature-engineering gain over the Phase II "
         "xgb (workload, Kalman role state, teammate vacancy: -0.0129 log loss); the hierarchical empirical-Bayes shrinkage "
         "contributes only -0.0020, below its pre-registered minimum. Not Validated; does not replace Phase II p_play.")
CACHE = D.P3 / "shadow"


def player_log_from(g, p):
    """Same construction as data.player_log (completed games only)."""
    q = p.merge(g[["game_id", "tip", "date_et"]], on="game_id")
    q["day"] = pd.to_datetime(q.date_et).map(pd.Timestamp.toordinal)
    return q[["game_id", "athlete_id", "team_id", "minutes", "starter", "tip", "day"]].sort_values(["athlete_id", "tip"])


def build_features(f, log, completed):
    """Production feature builder. f: Phase II frame rows (completed + upcoming; `played` of upcoming rows ignored);
    log: player log of completed games only; completed: bool mask over f (rows whose outcome is known).
    Returns (X float32 matrix in play.xgb_frame column order, frame with kf/workload/eb columns)."""
    f = f.reset_index(drop=True).copy()
    completed = np.asarray(completed, bool)
    f.loc[~completed, "played"] = 0
    ks = D.kalman_states(log, FE.KF["q"], FE.KF["r"], FE.KF["kappa"], FE.KF["clip"])
    f = pd.concat([f, D.attach_kalman(f, ks, FE.KF["q"], FE.KF["kappa"]).reindex(f.index)], axis=1)
    f = pd.concat([f, D.workload(f, log)], axis=1)
    f["absm"] = f.exp_margin.abs()
    e = PL.eb_features(f, update=completed)
    X = PL.xgb_frame(f, e)
    return X, f, e


def _model(f, X, completed, now):
    """Frozen-config booster, refit at most weekly (cached); trained on completed rows of seasons >= 2019."""
    CACHE.mkdir(parents=True, exist_ok=True)
    week = pd.Timestamp(now).isocalendar()
    path = CACHE / f"xgb_{week[0]}w{week[1]:02d}_{CFG['n_estimators']}_{CFG['max_depth']}_{CFG['learning_rate']}.json"
    m = gbm(CFG["n_estimators"], CFG["max_depth"], CFG["learning_rate"])
    if path.exists():
        m.load_model(path)
        return m, "cached"
    tr = completed & (f.season.to_numpy() >= 2019)
    m.fit(X[tr].to_numpy(np.float32), f.played.to_numpy()[tr])
    m.save_model(path)
    return m, "refit"


def shadow_player_p_play(games, players, inj, info, now, f=None, phase2=None):
    t0 = time.time()
    tnow = pd.Timestamp(now)
    up = games[~games.completed & (games.status_type_name == "STATUS_SCHEDULED")
               & (games.tip > tnow + pd.Timedelta(minutes=10)) & (games.tip < tnow + pd.Timedelta(hours=WINDOW_HOURS))]
    if up.empty:
        return {}
    snap = {"injury_snapshot": info.get("snapshot", {}), "official_pdf_utc": info.get("official_pdf_utc"),
            "latest_report_utc": info.get("latest_report_utc")}
    status = audit.status("BB-E19")
    lim_base = [f"Shadow model {MODEL_VERSION}; BB-E19 audit status read at forecast time: {status}", CLAIM]
    try:
        if f is None:
            f = P.frame(games, players, P.status_for(inj, games, 1, live_as_of=now), first_season=2015)
        f = f.reset_index(drop=True)
        done = set(games.game_id[games.completed])
        completed = f.game_id.isin(done).to_numpy()
        te_mask = f.game_id.isin(set(up.game_id)).to_numpy()
        log = player_log_from(games[games.completed], players[players.game_id.isin(done)])
        X, ff, e = build_features(f, log, completed)
        model, how = _model(ff, X, completed, now)
        Xm = X.to_numpy(np.float32)
        p = np.full(len(f), np.nan)
        p[te_mask] = cap(model.predict_proba(Xm[te_mask])[:, 1], ff.status.to_numpy()[te_mask])
        bad = ~np.isfinite(Xm).all(axis=1)          # any missing / non-finite feature -> fallback
        fatal = None
    except Exception as ex:   # any failure: record fallback for every upcoming row we can identify
        fatal = f"{type(ex).__name__}: {ex}"
        f = None
    gm = games.set_index("game_id")
    out = {}
    rows = (f[te_mask] if f is not None else pd.DataFrame())
    ph = phase2 or {}
    if fatal:
        for eid, v in ph.items():
            out[eid] = {"p_play_v3": None, "p_play_phase2": v, "fallback": True, "fallback_reason": fatal,
                        "model_version": MODEL_VERSION, "snapshot": snap, "limitations": lim_base}
        return out
    idx = np.where(te_mask)[0]
    for i in idx:
        r = f.iloc[i]
        eid = f"nba-{int(r.game_id)}:p{int(r.athlete_id)}"
        tip = gm.loc[r.game_id, "tip"]
        miss = bool(bad[i]) or not np.isfinite(p[i])
        out[eid] = {"p_play_v3": None if miss else round(float(p[i]), 5), "p_play_phase2": ph.get(eid),
                    "fallback": miss, "fallback_reason": "missing or non-finite model feature: use Phase II p_play" if miss else None,
                    "model_version": MODEL_VERSION, "snapshot": snap,
                    "hours_to_tip": round((tip - tnow).total_seconds() / 3600, 1),
                    "limitations": lim_base + [horizon_note(tip, now),
                                               "Trained on the injury report 1 hour before tip (horizon mismatch otherwise)"],
                    "audit_status_BB_E19": status, "claim": CLAIM, "model_source": how,
                    "runtime_s": round(time.time() - t0, 1)}
    return out
