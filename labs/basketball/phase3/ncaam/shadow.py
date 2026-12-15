"""Shadow-mode candidate ncaam-v3.0-kf (hierarchical dynamic margin filter, frozen spec bb_ncaam_kf_v1).

Audit conditions: shadow only, recorded alongside ncaam-v2.0, never replacing it. DRY-RUN: nothing here writes the ledger.

Interface
  shadow_ncaam(games, now=None) -> {event_id: {"p_home_v3", "margin_mean", "margin_sd", "margin_q05", "margin_q95",
        "state_var", "gp_home", "gp_away", "new_home", "new_away", "missing_conference", "in_eligible_population", "game_id"}}
      `games`: DataFrame in the phase-2 / Phase I processed layout (completed + scheduled rows). Results of games with
      tip > `now` are treated as unknown (strictly pre-game); upcoming games = not completed, tip in (now+10min, now+WINDOW).
      The dict values for p_home_v3 are usable as factors.alternative_p_home["ncaam_v3_kf"].
  records(games, now=None) -> list of ledger-format dicts with model_version "ncaam-v3.0-kf" (kind game, lab basketball).
  calibration_report(p, y, ...) / drift_flags(...): monitoring hooks (see below).
Method: kf.run with the frozen tune_kf.json best parameters over all history (warm-up 2011), then the walk-forward heads
(G0 for p_home, T1v for the margin distribution) refit on all eligible completed games of seasons >= 2013 before `now`.
Unseen teams: handled by the filter (prior mean -new_off, variance v_new; flagged new_*); missing conference ids: team keeps
its own prior (no conference pooling) and the record is flagged. Games outside the Phase I eligible population are forecast
but flagged `in_eligible_population` False (v2.0 does not forecast them)."""
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from scipy.stats import t as tdist
from apex import ROOT
from labs.basketball.phase2 import audit
from labs.basketball.phase3.ncaam import data as D, kf, heads as H, signals
from labs.basketball.tune import eligible

MODEL_VERSION = "ncaam-v3.0-kf"
EXPERIMENTS = ["BB-E50", "BB-E57"]
WINDOW_HOURS = 48
LIMIT_TEXT = ("Shadow candidate. Its gain over the Phase I logit model (ncaam-v2.0 basis) is NOT statistically established "
              "(BB-E50 audited Inconclusive: -0.0011 log loss [-0.0023,+0.0001]); the audited gains are against a tuned Elo baseline "
              "and on 2008-10 seasons, and the gain is concentrated in non-conference and early-season games. "
              "On the 2008-10 holdout it was worse calibrated than Phase I. Not for user-facing claims of improvement.")


def prepare(games: pd.DataFrame, now) -> pd.DataFrame:
    g = games[games.completed | (games.status_type_name == "STATUS_SCHEDULED")].copy()
    g = g.sort_values(["tip", "game_id"]).reset_index(drop=True)
    g["tip"] = pd.to_datetime(g.tip, utc=True)
    if now is not None:
        g.loc[g.tip > pd.Timestamp(now), "completed"] = False       # results after `now` are unknown
    g["eligible"] = eligible(g, "ncaam")
    g["margin"] = g.home_score - g.away_score
    g["total"] = g.home_score + g.away_score
    g["conf"] = g.conference_competition.fillna(False).astype(int)
    g["neutral_i"] = g.neutral.astype(int)
    g["hc"] = 1 - g.neutral_i
    g["y"] = (g.margin > 0).astype(float)
    g["gid"] = np.arange(len(g))
    return g


def fitted_heads(sig: pd.DataFrame):
    d = sig[sig.completed & sig.eligible & (sig.season >= 2013)].copy()
    d[["gp_h", "gp_a"]] = d[["gp_h", "gp_a"]].fillna(0)
    return H.Head("gauss").fit(d), H.Head("t", het=["gap", "early", "neutral", "conf", "sv"]).fit(d)


def _feat(u):
    u = u.copy()
    u["gp_h"], u["gp_a"] = u.gp_h.fillna(0), u.gp_a.fillna(0)
    return u


def shadow_ncaam(games: pd.DataFrame, now=None) -> dict:
    now = pd.Timestamp(now or datetime.now(timezone.utc))
    now = now.tz_localize("UTC") if now.tzinfo is None else now.tz_convert("UTC")
    g = prepare(games, now)
    r = kf.run(g, signals.best("kf"))
    sig = g.join(r)
    hg, ht = fitted_heads(sig)
    up = sig[~sig.completed & (sig.tip > now + pd.Timedelta(minutes=10)) & (sig.tip < now + pd.Timedelta(hours=WINDOW_HOURS))]
    up = up[up.mu.notna()]
    if "time_valid" in up:
        up = up[up.time_valid.fillna(True).astype(bool)]
    out = {}
    if up.empty:
        return out
    up = _feat(up)
    Z0 = np.zeros((len(up), 0))
    mg, sg, eg = hg._mean_scale(hg.theta, up, H._x(up, hg.het), Z0)
    p = 1 - hg.cdf(0.0, mg, sg, eg)
    m, s, ex = ht._mean_scale(ht.theta, up, H._x(up, ht.het), Z0)
    nu = 1.5 + np.exp(ex[0])
    sd = s * np.sqrt(nu / (nu - 2))
    q05, q95 = m + s * tdist.ppf(0.05, nu), m + s * tdist.ppf(0.95, nu)
    miss = (up.home_conference_id.isna() | up.away_conference_id.isna()).to_numpy()
    for i, (idx, row) in enumerate(up.iterrows()):
        out[f"ncaam-{int(row.game_id)}"] = {
            "game_id": int(row.game_id), "p_home_v3": float(np.clip(p[i], 1e-4, 1 - 1e-4)), "margin_mean": float(m[i]),
            "margin_sd": float(sd[i]), "margin_q05": float(q05[i]), "margin_q95": float(q95[i]), "state_var": float(row.v),
            "gp_home": int(row.gp_h), "gp_away": int(row.gp_a), "new_home": bool(row.new_h), "new_away": bool(row.new_a),
            "missing_conference": bool(miss[i]), "in_eligible_population": bool(row.eligible), "nonconference": bool(row.conf == 0),
            "tip": row.tip.isoformat(), "description": f"{row.away_display_name} at {row.home_display_name}" + (" (neutral site)" if row.neutral else "")}
    return out


def records(games: pd.DataFrame, now=None, shadow: dict = None) -> list:
    now_ts = pd.Timestamp(now or datetime.now(timezone.utc))
    shadow = shadow if shadow is not None else shadow_ncaam(games, now_ts)
    status = audit.text(EXPERIMENTS)                      # read from research/audits/*.json at forecast time
    out = []
    for eid, v in shadow.items():
        notes = []
        if v["new_home"] or v["new_away"]:
            notes.append("a team is new to the rating history (prior mean below average, wide variance)")
        if v["missing_conference"]:
            notes.append("conference id missing for a team (no conference pooling)")
        if not v["in_eligible_population"]:
            notes.append("outside the Phase I evaluation population (a team had <15 games last season)")
        out.append({"event_id": eid, "sport": "ncaam", "kind": "game", "lab": "basketball", "event_start": v["tip"],
                    "description": v["description"], "model_version": MODEL_VERSION, "experiment_id": "BB-E50",
                    "information_cutoff": now_ts.isoformat(),
                    "distribution": {"p_home": round(v["p_home_v3"], 4), "margin_mean": round(v["margin_mean"], 2),
                                     "margin_sd": round(v["margin_sd"], 2), "margin_q05": round(v["margin_q05"], 2),
                                     "margin_q95": round(v["margin_q95"], 2)},
                    "assumptions": ["Student-t heteroscedastic margin around a Kalman-filtered strength difference",
                                    "Schedule and venue as listed by ESPN at snapshot", "SHADOW mode: recorded alongside ncaam-v2.0"],
                    "missing_information": ["injuries and lineups", "transfers / roster changes (except none used)", "total points not modelled"] + notes,
                    "limitations": [f"Audit status at forecast time: {status}", LIMIT_TEXT, "Research forecast, not betting advice"],
                    "factors": {"state_var": round(v["state_var"], 3), "games_played_home": v["gp_home"], "games_played_away": v["gp_away"],
                                "nonconference": v["nonconference"], "alternative_p_home": {}},
                    "data_completeness": f"Results through {now_ts:%Y-%m-%dT%H:%MZ}; frozen spec bb_ncaam_kf_v1"})
    return out


# ---- calibration monitoring hooks -------------------------------------------------------------------------------
def calibration_report(p, y, nonconf=None, early=None, p_v2=None, n_bins=10) -> dict:
    """p, y arrays of settled shadow forecasts (p_home, home win). Optional masks: nonconf, early (min games <=10), p_v2 =
    ncaam-v2.0 probabilities for the same events (paired comparison)."""
    from apex import metrics as M
    p, y = np.asarray(p, float), np.asarray(y, float)
    rep = {"n": int(len(y)), "log_loss": M.log_loss(y, p), "brier": M.brier(y, p), "ece": M.ece(y, p, n_bins) if len(y) else None,
           "mean_p": float(p.mean()) if len(y) else None, "home_rate": float(y.mean()) if len(y) else None,
           "bins": M.calibration_bins(y, p, n_bins) if len(y) else []}
    for name, mask in (("nonconference", nonconf), ("early_season", early)):
        if mask is not None and np.asarray(mask).sum():
            mk = np.asarray(mask, bool)
            rep[name] = {"n": int(mk.sum()), "log_loss": M.log_loss(y[mk], p[mk])}
    if p_v2 is not None and len(y):
        d = M.log_loss_each(y, p) - M.log_loss_each(y, np.asarray(p_v2, float))
        rep["vs_v2_mean_logloss_diff"] = float(d.mean())
    return rep


def drift_flags(rep: dict, min_n=150, max_ece=0.05, max_gap=0.04) -> list:
    """Return human-readable flags; empty when n is too small to judge (PROTOCOL_HOLDOUT: >=100 games descriptive)."""
    f = []
    if rep["n"] < min_n:
        return f
    if rep["ece"] is not None and rep["ece"] > max_ece:
        f.append(f"ECE {rep['ece']:.3f} > {max_ece}")
    if abs(rep["mean_p"] - rep["home_rate"]) > max_gap:
        f.append("mean predicted home win differs from observed home rate")
    if rep.get("vs_v2_mean_logloss_diff", 0) > 0.02:
        f.append("worse than ncaam-v2.0 by > 0.02 log loss")
    return f
