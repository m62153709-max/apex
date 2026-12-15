"""Prospective forecasts (ledger) for games not yet started, and the dashboard export.

Uses the configuration frozen on validation (config.json). Coefficients are fit on seasons < 2026, exactly as in the
tested walk-forward procedure; team/QB state includes every completed game in the downloaded files.
"""
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

from apex import EXPORT, MANIFESTS, experiment, ledger, scoring
from labs.football import features as F
from labs.football.games import FULL, TOTAL, build, key_weights, margin_pmf, walk, xgb

HERE = Path(__file__).resolve().parent
ET = ZoneInfo("America/New_York")
VERSION = "nfl-gamemodel-v1.0"
LAST_WEEK = 15


def kickoff(x):
    return datetime.fromisoformat(f"{x.gameday}T{x.gametime}").replace(tzinfo=ET).astimezone(timezone.utc)


def ridge_raw(d, cols, target, alpha, train):
    """Ridge on standardised features, returned as raw-unit intercept and coefficients."""
    X = d[cols].to_numpy(float)[train]
    sc = StandardScaler().fit(X)
    r = Ridge(alpha=alpha).fit(sc.transform(X), target[train])
    c = r.coef_ / sc.scale_
    return float(r.intercept_ - c @ sc.mean_), dict(zip(cols, map(float, c)))


def fit_predict(d, cols, target, train, make, proba=False):
    X = d[cols].to_numpy(float)
    sc = StandardScaler().fit(X[train])
    mod = make().fit(sc.transform(X[train]), target[train])
    Z = sc.transform(X)
    return mod.predict_proba(Z)[:, 1] if proba else mod.predict(Z)


def main():
    cfg = json.loads((HERE / "config.json").read_text())
    g = F.load_games()
    agg = F.load_pbp_agg()
    d, T, qbv, ratings = build(cfg, g, agg)
    now = datetime.now(timezone.utc)
    d["kick"] = [kickoff(x) for x in d.itertuples()]

    # ---- data currency
    done = d[d.result.notna()]
    overdue = d[d.result.isna() & (d.kick < now - timedelta(hours=4))]
    in_progress = d[d.result.isna() & (d.kick <= now) & (d.kick >= now - timedelta(hours=4))]
    missing_pbp = [i for i in done[done.season == 2026].game_id if not any((i, t) in agg[0] for t in F.CITY)]
    assert overdue.empty, f"results missing for finished games: {list(overdue.game_id)}"
    assert not missing_pbp, f"play-by-play missing: {missing_pbp}"
    last = max(done.kick)
    temp26 = int(done[done.season == 2026].temp.notna().sum())
    currency = (f"{int((done.season == 2026).sum())} completed 2026 games with scores and play-by-play; latest "
                f"kicked off {last:%Y-%m-%d %H:%M} UTC. In progress and excluded: {list(in_progress.game_id) or 'none'}. "
                f"Observed temperature present for only {temp26} of the 2026 games.")
    print(currency)

    # ---- models
    train = ((d.season < 2026) & d.result.notna()).to_numpy()
    margin = d.result.fillna(0).to_numpy(float)
    y = (margin > 0).astype(int)
    ok = train & (margin != 0)
    make_lr = lambda: LogisticRegression(C=cfg["C"], max_iter=5000)
    p_logit = fit_predict(d, FULL, y, ok, make_lr, True)
    p_all = {"logit_full": p_logit,
             "gbm": fit_predict(d, FULL, y, ok, xgb(cfg["gbm"]), True),
             "elo": 1 / (1 + 10 ** (-F.elo_run(d, **cfg["elo"])[0] / 400)),
             "elo_qb": 1 / (1 + 10 ** (-F.elo_run(d, **cfg["elo"], qb_c=cfg["qb_c"],
                                                  qb_delta=d.d_qbd.to_numpy())[0] / 400))}
    chosen = cfg["ledger_model"]
    exp_id = {"gbm": "NFL-E03", "logit_full": "NFL-E02", "elo": "NFL-E01", "elo_qb": "NFL-E04"}[chosen]

    i0, c = ridge_raw(d, FULL, margin, cfg["ridge_alpha"], train)
    mu = i0 + d[FULL].to_numpy(float) @ np.array([c[k] for k in FULL])
    base_total = 2 * d.lg_pts.to_numpy(float)
    t0, tc = ridge_raw(d, TOTAL, d.total.fillna(0).to_numpy(float) - base_total, cfg["total_alpha"], train)
    tmu = base_total + t0 + d[TOTAL].to_numpy(float) @ np.array([tc[k] for k in TOTAL])
    e5, e6 = experiment.load("NFL-E05")[1], experiment.load("NFL-E06")[1]
    sd_m = float(e5[e5.season == 2026]["sigma__ridge_margin"].iloc[0])
    sd_t = float(e6[e6.season == 2026]["sigma__ridge_total"].iloc[0])
    wf = walk(d[d.result.notna()].reset_index(drop=True), FULL, range(2010, 2026),
              lambda: Ridge(alpha=cfg["ridge_alpha"]), done.result.to_numpy(float), np.ones(len(done), bool))
    res = done.result.to_numpy(float) - wf
    use = np.isfinite(wf) & (done.season < 2026).to_numpy()
    W = key_weights(done.result.to_numpy(float)[use], wf[use], np.full(use.sum(), np.std(res[use])))

    # ---- ledger
    future = d[d.result.isna() & (d.season == 2026) & (d.week <= LAST_WEEK) & (d.kick > now + timedelta(minutes=10))]
    rows = []
    for i, x in future.iterrows():
        xs, pmf = margin_pmf(mu[[i]], np.array([sd_m]), W)
        cdf = pmf[0].cumsum()
        flags = []
        for side in ("home", "away"):
            tm, listed = x[f"{side}_team"], x[f"{side}_qb_id"]
            if isinstance(listed, str) and T[tm]["last_qb"] != listed:
                flags.append(f"{tm} listed QB {x[f'{side}_qb_name']} did not start the team's last completed game")
        dist = {"p_home": round(float(p_all[chosen][i]), 4), "margin_mean": round(float(mu[i]), 2),
                "margin_sd": round(sd_m, 2), "margin_q05": int(xs[(cdf >= .05).argmax()]),
                "margin_q95": int(xs[(cdf >= .95).argmax()]),
                "p_abs_margin_3": round(float(pmf[0][np.abs(xs) == 3].sum()), 4),
                "p_abs_margin_7": round(float(pmf[0][np.abs(xs) == 7].sum()), 4),
                "total_mean": round(float(tmu[i]), 2), "total_sd": round(sd_t, 2),
                "total_q05": round(float(tmu[i] - 1.645 * sd_t), 1), "total_q95": round(float(tmu[i] + 1.645 * sd_t), 1)}
        pending = [t for t in (x.home_team, x.away_team)
                   if ((in_progress.home_team == t) | (in_progress.away_team == t)).any()
                   or ((future.kick < x.kick) & ((future.home_team == t) | (future.away_team == t))).any()]
        missing = ["injuries and inactives (not modelled here)", "forecast weather (neutral values: outdoor wind 8 mph, 60F)",
                   "confirmed starting QBs (taken from the nflverse schedule file)", *flags]
        if pending:
            missing.append(f"results of earlier unfinished games for {', '.join(pending)}")
        rec = ledger.record({
            "event_id": x.game_id, "sport": "nfl", "event_start": x.kick.isoformat(),
            "description": f"{x.away_team} at {x.home_team}, 2026 week {x.week}", "model_version": VERSION,
            "experiment_id": exp_id, "information_cutoff": now.isoformat(), "distribution": dist,
            "assumptions": [f"p_home from {chosen} (lowest validation log loss); margin and total from ridge models",
                            "listed starters play", "retractable roofs with blank status are closed"],
            "missing_information": missing,
            "limitations": ["p_home and margin_mean come from different models and can disagree slightly",
                            "closing market was a better predictor than these models in the backtest",
                            "research forecast, not betting advice"],
            "factors": {"elo_diff_with_home": round(float(x.elo * 100), 1), "qb_value_diff": round(float(x.d_qb), 4),
                        "rest_diff_days": float(x.rest), "travel_1000km": round(float(x.travel), 2),
                        "home_qb": x.home_qb_name, "away_qb": x.away_qb_name,
                        "alternative_p_home": {k: round(float(v[i]), 4) for k, v in p_all.items() if k != chosen}},
            "data_completeness": currency})
        dist = rec["distribution"]
        rows.append([x.game_id, rec["event_start"], x.away_team, x.home_team, dist["p_home"], dist["margin_mean"],
                     dist["total_mean"], dist["margin_q05"], dist["margin_q95"]])
    print(pd.DataFrame(rows, columns=["game", "start_utc", "away", "home", "p_home", "margin", "total", "q05", "q95"])
          .to_string(index=False))
    print("ledger records verified:", ledger.verify())

    export(cfg, d, done, T, qbv, ratings, i0, c, t0, tc, sd_m, sd_t, rows, currency, now)


def export(cfg, d, done, T, qbv, ratings, i0, c, t0, tc, sd_m, sd_t, forecasts, currency, now):
    repl = cfg["team"]["qb_prior"]
    cur = d[(d.season == 2026)]
    names = {}
    for x in d.itertuples():
        for side in ("home", "away"):
            if isinstance(getattr(x, f"{side}_qb_id"), str):
                names[getattr(x, f"{side}_qb_id")] = getattr(x, f"{side}_qb_name")
    teams, players, means = [], [], []
    for tm in sorted(set(cur.home_team)):
        t = T[tm]
        nxt = cur[cur.result.isna() & (cur.kick > now) & ((cur.home_team == tm) | (cur.away_team == tm))]
        qid = t["last_qb"]
        if len(nxt):
            x = nxt.iloc[0]
            qid = x.home_qb_id if x.home_team == tm else x.away_qb_id
        v = qbv.get(qid, repl)
        feats = {"elo": (ratings[tm] - 1500) / 100, "d_win": t["win"], "d_pm": t["pm"], "d_off": t["off"],
                 "d_def": t["def"], "d_soff": t["soff"], "d_sdef": t["sdef"], "d_qb": v,
                 "d_qbd": v - (t["qbavg"] if t["qbavg"] is not None else v)}
        teams.append({"id": tm, "name": tm, "rating": sum(c[k] * val for k, val in feats.items())})
        players.append({"id": qid, "name": f"{names.get(qid, qid)} (QB)", "team": tm,
                        "margin_impact": round((c["d_qb"] + c["d_qbd"]) * (v - repl), 2), "evidence": "estimated"})
        means.append(t)
    avg = float(np.mean([t["rating"] for t in teams]))
    for t in teams:
        t["rating"] = round(t["rating"] - avg, 2)
    home_adv = i0 + c["home"] + c["elo"] * cfg["elo"]["hfa"] / 100 + c["wind"] * 8

    reg = done[done.season == 2026]
    ref = {"s_off": 2 * np.mean([t["off"] for t in means]), "s_def": 2 * np.mean([t["def"] for t in means]),
           "s_pf": 2 * np.mean([t["pf"] for t in means]), "s_pa": 2 * np.mean([t["pa"] for t in means]),
           "s_plays": 2 * np.mean([t["plays"] for t in means]), "s_qb": float(reg.s_qb.tail(64).mean()),
           "home": 1.0, "dome": 0.0, "wind": 8.0, "cold": 0.0}
    total_mean = 2 * float(d.lg_pts.iloc[-1]) + t0 + sum(tc[k] * ref[k] for k in TOTAL)

    def adj(key, label, unit, cm, ct, lo, hi, step, note, ev="estimated"):
        return {"key": key, "label": label, "unit": unit, "coef_margin": round(cm, 4), "coef_total": round(ct, 4),
                "min": lo, "max": hi, "step": step, "default": 0, "evidence": ev, "note": note}

    sim = {"kind": "margin", "teams": teams, "home_adv": round(home_adv, 2), "sigma_margin": round(sd_m, 2),
           "total_mean": round(total_mean, 2), "sigma_total": round(sd_t, 2),
           "adjustments": [
               adj("rest_diff", "Rest advantage (home minus away)", "days", c["rest"], 0, -7, 7, 1,
                   "Ridge coefficient; ablation shows little or no out-of-sample value."),
               adj("travel", "Away travel distance", "1000 km", c["travel"], 0, 0, 5, 0.5,
                   "Ridge coefficient; no measurable out-of-sample value."),
               adj("wind", "Wind above 8 mph (outdoors)", "mph", 0, tc["wind"], -8, 25, 1,
                   "Affects total only. Fit on observed, not forecast, wind."),
               adj("dome", "Dome or closed roof", "yes=1", 0, tc["dome"], 0, 1, 1, "Affects total only."),
               adj("cold", "Below 40F", "yes=1", 0, tc["cold"], 0, 1, 1, "Affects total only.")],
           "players": players}

    board = {i: scoring.score(i) for i in experiment.all_ids() if i.startswith("NFL-")}
    metas = {i: experiment.load(i)[0] for i in board}
    perf, ci = [], []
    for i, s in board.items():
        t = s["splits"]["test"]
        for n in dict.fromkeys([metas[i]["baseline"], metas[i]["primary"], *(["market"] if "market" in t["models"] else [])]):
            v = t["models"][n]
            perf.append([i, n, v["n"], *[round(v[k], 4) if k in v else None for k in ("log_loss", "crps", "mae")]])
        dlt = t["vs_baseline"][metas[i]["primary"]]
        ci.append([i, metas[i]["title"], round(dlt["mean"], 4), round(dlt["ci95"][0], 4), round(dlt["ci95"][1], 4),
                   metas[i]["status"]])

    manifest = [json.loads(l) for l in (MANIFESTS / "nfl.jsonl").read_text().splitlines()]
    def ds(name, key, url, rows, cov, lim):
        assert any(key in r["url"] for r in manifest)
        return {"name": name, "source": "nflverse-data", "url": url, "license": "CC-BY-4.0", "rows": rows,
                "coverage": cov, "limitations": lim}
    stats_rows = sum(len(pd.read_parquet(F.path("stats_player", f"stats_player_week_{y}.parquet"), columns=["season"]))
                     for y in F.YEARS)
    pbp_rows = sum(len(pd.read_parquet(F.path("pbp", f"play_by_play_{y}.parquet"), columns=["week"])) for y in F.YEARS)
    out = {"sport": "nfl", "title": "NFL research: game and player distributions", "as_of": now.isoformat(),
           "datasets": [
               ds("Schedules and results", "schedules", F.BASE + "schedules/games.csv", int(len(done)),
                  "2006-2026 completed games", currency),
               ds("Play-by-play", "/pbp/", F.BASE + "pbp/", int(pbp_rows), "2006-2026",
                  "EPA is model-derived by nflfastR, not an observation."),
               ds("Weekly player stats", "stats_player", F.BASE + "stats_player/", int(stats_rows), "2006-2026",
                  "No rows for players without a recorded stat.")],
           "tables": [
               {"title": "Test-period scores (2022-2026)", "columns": ["experiment", "model", "n", "log_loss", "crps", "mae"],
                "rows": perf, "note": "'market' is a benchmark only and never a model input."},
               {"title": "Primary minus baseline (test)",
                "columns": ["experiment", "title", "delta", "ci_lo", "ci_hi", "author_status"], "rows": ci,
                "note": "Negative is better. Date-clustered paired bootstrap."},
               {"title": "Prospective forecasts in the ledger",
                "columns": ["game", "start_utc", "away", "home", "p_home", "margin", "total", "margin_q05", "margin_q95"],
                "rows": forecasts, "note": "Recorded before kickoff; not betting advice."}],
           "assumptions": ["Margins are home minus away.", "Listed starting QBs play.",
                           "Team ratings are points relative to an average team and include the listed QB."],
           "limitations": ["Injuries other than the listed QB are not modelled.",
                           "The closing market outperformed every model for win probability, margin and total.",
                           "Simulator home advantage is set to zero at neutral sites; the simulator total is not team-specific.",
                           "Player margin impact is versus a low-sample replacement QB, a model estimate, not a causal effect.",
                           "2026 observed weather is largely missing."],
           "simulator": sim}
    p = EXPORT / "sports" / "nfl.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    print("home_adv", sim["home_adv"], "sigma", sim["sigma_margin"], "total", sim["total_mean"], sim["sigma_total"])
    print(sorted(((t["id"], t["rating"]) for t in teams), key=lambda z: -z[1]))
    print([(p["name"], p["team"], p["margin_impact"]) for p in players])


if __name__ == "__main__":
    main()
