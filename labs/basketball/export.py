"""Dashboard exports artifacts/export/sports/{nba,ncaam}.json. All numbers are computed here, none typed."""
import json
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from apex import ROOT, EXPORT, RAW, ledger
from apex.scoring import score
from apex import experiment
from labs.basketball import common as C
from labs.basketball.exp_ncaam import frame as ncaam_frame

OUT = EXPORT / "sports"
AS_OF = "2026-12-14 (results through 2026-12-13 US time)"


def datasets(sport, games, players=None):
    raw = sum(1 for _ in (RAW / sport).rglob("*.parquet") if "intelligence" not in str(_))
    done = games[games.completed]
    d = [{"name": "Game results, team box scores and schedules (sportsdataverse, ESPN-derived)",
          "source": "github.com/sportsdataverse/sportsdataverse-data releases",
          "url": "https://github.com/sportsdataverse/sportsdataverse-data/releases", "license": "CC-BY-4.0",
          "rows": int(len(done)), "coverage": f"seasons {int(done.season.min())}-{int(done.season.max())}, {raw} parquet files",
          "limitations": "ESPN-derived; a few games lack box scores (see data/processed/basketball/validation.json)"},
         {"name": "ESPN public scoreboard JSON", "source": "site.api.espn.com",
          "url": "https://site.api.espn.com/apis/site/v2/sports/basketball/", "license": "ESPN terms; facts only",
          "rows": int(len(list((RAW / sport / "scoreboard").glob("*.json")))), "coverage": "Dec 11-22 2026 snapshots",
          "limitations": "rows = number of daily snapshot files; used for latest results and start times"}]
    if players is not None:
        d.append({"name": "Player box scores", "source": "sportsdataverse espn_nba_player_boxscores",
                  "url": "https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_nba_player_boxscores",
                  "license": "CC-BY-4.0", "rows": int(len(players)), "coverage": "2004-2027 (to 2026-12-12)",
                  "limitations": "no tracking or lineup data used"})
        d.append({"name": "Official NBA injury reports", "source": "sportsdataverse nba_stats_injury_report",
                  "url": "https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/nba_stats_injury_report",
                  "license": "CC-BY-4.0 (repository)",
                  "rows": int(sum(len(pd.read_parquet(f, columns=["season"])) for f in
                                  (RAW / "nba" / "nba_stats_injury_report").glob("*.parquet"))), "coverage": "2018-19 to 2026-27",
                  "limitations": "a few reports carry date-only timestamps"})
    return d


def results_table(ids):
    rows = []
    for i in ids:
        meta, _ = experiment.load(i)
        t = score(i)["splits"]["test"]
        m, b, p = t["loss_metric"], meta["baseline"], meta["primary"]
        d = t["vs_baseline"][p]
        rows.append([i, meta["title"], t["models"][p]["n"], m, b, round(t["models"][b][m], 4), p,
                     round(t["models"][p][m], 4), round(d["mean"], 4), f"[{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]"])
    return {"title": "Test-season results (2023-2027)",
            "columns": ["id", "experiment", "n", "loss", "baseline", "baseline loss", "primary", "primary loss", "delta", "95% CI"],
            "rows": rows, "note": "Recomputed by apex.scoring. Negative delta = primary better. Unaudited."}


def hypothesis_table(sport):
    H = json.loads((ROOT / "research" / "hypotheses" / "basketball.json").read_text())
    return {"title": "Hypotheses", "columns": ["id", "hypothesis", "status", "finding"],
            "rows": [[h["id"], h["title"], h["status"], h["finding"]] for h in H if sport in h["sport"]],
            "note": "Pre-registered rule; test seasons 2023-2027."}


def lin(d, y, cols):
    m = LinearRegression(fit_intercept=False).fit(d[cols], d[y])
    res = d[y] - m.predict(d[cols])
    return dict(zip(cols, m.coef_)), float(np.sqrt(np.mean(res ** 2)))


def simulator(sport):
    """Additive approximation of the rating models: margin = rating[h]-rating[a]+home_adv*home+adjustments."""
    if sport == "nba":
        g, first = C.nba_model_frame(None), 2006
    else:
        g, first = ncaam_frame(None), 2013
        g["b2b_diff"] = g.b2b_h - g.b2b_a
    g["home_court"] = 1 - g.neutral.astype(int)
    g["elo_gap"] = g.elo_h - g.elo_a
    g["net_gap"] = (g.off_h - g.def_h - g.off_a + g.def_a) * g.eff_pace / 100
    g["hca_pts"] = g.lg_hca * g.eff_pace / 100 * g.home_court
    g["b2b_diff"] = g.b2b_h - g.b2b_a
    if sport == "nba":
        adj = ["b2b_diff", "altitude", "miles_diff"]
    else:
        adj = ["b2b_diff"]
    cur = int(g[g.completed].season.max())
    d = g[g.completed & g.eligible & (g.season >= first)]
    coef, sigma = lin(d, "margin", ["elo_gap", "net_gap", "hca_pts", "home_court"] + adj)
    home_adv = coef["home_court"] + coef["hca_pts"] * d[d.season == cur].hca_pts.replace(0, np.nan).mean()
    # total: league level + pace/efficiency, with the same adjustments
    tm = LinearRegression().fit(d[["eff_total"] + adj], d.total)
    total_coef = dict(zip(["eff_total"] + adj, tm.coef_))
    sigma_total = float(np.sqrt(np.mean((d.total - tm.predict(d[["eff_total"] + adj])) ** 2)))
    # current team ratings: latest pre-game values (upcoming game if scheduled, else last played)
    teams = {}
    s = g[g.season == cur].sort_values("tip")
    for side, other in (("h", "a"), ("a", "h")):
        name = "home_display_name" if side == "h" else "away_display_name"
        tid = "home_id" if side == "h" else "away_id"
        nxt = s[~s.completed].groupby(tid).head(1)
        lst = s[s.completed].groupby(tid).tail(1)
        for r, upcoming in [(x, False) for x in lst.itertuples()] + [(x, True) for x in nxt.itertuples()]:
            t = getattr(r, tid)
            rec = (upcoming, r.tip, getattr(r, name), getattr(r, f"elo_{side}"),
                   getattr(r, f"off_{side}") - getattr(r, f"def_{side}"), r.eligible, r.lg_pace)
            if t not in teams or (upcoming and not teams[t][0]) or (upcoming == teams[t][0] and
                                                                   (rec[1] < teams[t][1]) == upcoming):
                teams[t] = rec
    el = {t: v for t, v in teams.items() if v[5]}
    pace = float(np.mean([v[6] for v in el.values()]))
    raw = {t: coef["elo_gap"] * v[3] + coef["net_gap"] * v[4] * pace / 100 for t, v in el.items()}
    centre = float(np.mean(list(raw.values())))
    tl = [{"id": str(t), "name": el[t][2], "rating": round(float(raw[t] - centre), 2)} for t in sorted(raw, key=raw.get, reverse=True)]

    def adjustment(key, label, unit, col, lo, hi, step, evidence, note):
        return {"key": key, "label": label, "unit": unit, "coef_margin": round(float(coef[col]), 3),
                "coef_total": round(float(total_coef.get(col, 0.0)), 3), "min": lo, "max": hi, "step": step,
                "default": 0, "evidence": evidence, "note": note}

    adjs = [adjustment("back_to_back", "Back-to-back (home minus away)", "flag", "b2b_diff", -1, 1, 1, "estimated",
                       "Regression coefficient controlling for ratings; observational.")]
    if sport == "nba":
        adjs += [adjustment("altitude", "Altitude venue (Denver/Utah host)", "flag", "altitude", 0, 1, 1, "estimated",
                            "On top of normal home advantage."),
                 adjustment("travel", "Travel since last game (home minus away)", "1000 miles", "miles_diff", -3, 3, 0.25,
                            "estimated", "Effect of this size may not be distinguishable from zero; see BB-H04.")]
    players = []
    if sport == "nba":
        values = pd.read_pickle(C.OUT / "nba_player_values.pkl")
        inj = d[(d.season >= 2020) & (d.inj_has_h == 1) & (d.inj_has_a == 1)]
        c2, _ = lin(inj, "margin", ["elo_gap", "net_gap", "hca_pts", "home_court"] + adj + ["inj_diff"])
        names = pd.read_parquet(C.OUT / "nba_players.parquet", columns=["athlete_id", "athlete_display_name"]
                                ).drop_duplicates("athlete_id", keep="last").set_index("athlete_id").athlete_display_name
        for team, ids in values["roster"].items():
            if str(team) not in {t["id"] for t in tl}:
                continue
            for a in ids:
                v = values["players"][a]["value"]
                if v > 1.0 and values["players"][a]["min"] >= 15:
                    players.append({"id": str(a), "name": names.get(a, str(a)), "team": str(team),
                                    "margin_impact": round(float(c2["inj_diff"] * v), 2), "evidence": "estimated"})
        players.sort(key=lambda p: -p["margin_impact"])
    return {"kind": "margin", "teams": tl, "home_adv": round(float(home_adv), 2), "sigma_margin": round(sigma, 2),
            "total_mean": round(float(d[d.season == cur].total.mean()), 1), "sigma_total": round(sigma_total, 2),
            "adjustments": adjs, "players": players}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    nba = pd.read_parquet(C.OUT / "nba_games.parquet")
    mbb = pd.read_parquet(C.OUT / "ncaam_games.parquet")
    players = pd.read_parquet(C.OUT / "nba_players.parquet", columns=["game_id"])
    by = pd.read_csv(C.OUT / "home_margin_by_season.csv")
    common_assumptions = ["Margin and total are approximately Gaussian with constant spread",
                          "Simulator is an additive linear approximation of the scored models and was not itself scored",
                          "Team ratings carry over between seasons with shrinkage"]
    specs = {
        "nba": ("NBA forecasting", datasets("nba", nba, players), ["BB-E01", "BB-E02", "BB-E03", "BB-E04", "BB-E05", "BB-E08"],
                ["Player margin_impact is a box-score value proxy scaled by an injury-report regression: an estimate, "
                 "not a causal or RAPM measure; long-absent players are already reflected in team ratings",
                 "Simulator and ledger do not know today's injuries", "Experiments are Preliminary and unaudited",
                 "Player models are scored conditional on the player appearing"]),
        "ncaam": ("NCAA men's basketball forecasting", datasets("ncaam", mbb), ["BB-E06", "BB-E07"],
                  ["No roster, transfer or injury information; early-season ratings are weak",
                   "Only teams with >=15 games last season (Division I proxy)", "No player layer",
                   "Experiments are Preliminary and unaudited"])}
    for sport, (title, ds, ids, lims) in specs.items():
        sim = simulator(sport)
        ht = hypothesis_table(sport)
        col = "nba" if sport == "nba" else "ncaam_conf"
        home = {"title": "Home margin by season" + (" (regular season)" if sport == "nba" else " (conference games)"),
                "columns": ["season", "mean home margin (pts)"],
                "rows": [[int(s), round(float(v), 2)] for s, v in zip(by.season, by[col]) if pd.notna(v)],
                "note": "Non-neutral games. 2027 is partial."}
        nled = sum(f["sport"] == sport for f in ledger.forecasts())
        doc = {"sport": sport, "title": title, "as_of": AS_OF, "datasets": ds,
               "tables": [results_table(ids), ht, home],
               "assumptions": common_assumptions,
               "limitations": lims + [f"{nled} prospective {sport} forecasts recorded in the ledger; none scored yet"],
               "simulator": sim}
        (OUT / f"{sport}.json").write_text(json.dumps(doc, indent=1, default=float))
        print(sport, "teams", len(sim["teams"]), "home_adv", sim["home_adv"], "sigma", sim["sigma_margin"],
              "players", len(sim["players"]), [(a["key"], a["coef_margin"], a["coef_total"]) for a in sim["adjustments"]])
        print(" top", [(t["name"], t["rating"]) for t in sim["teams"][:6]])
        print(" players", [(p["name"], p["margin_impact"]) for p in sim["players"][:8]])


if __name__ == "__main__":
    main()
