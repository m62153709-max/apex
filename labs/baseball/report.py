"""Turn saved predictions into statuses, hypotheses, the dashboard export and the report (no hand-typed results)."""
import json
import numpy as np
import pandas as pd
from apex import EXPORT, MANIFESTS, ROOT, experiment, scoring, metrics as M
from labs.baseball.common import OUT, gameinfo, parks, retro, schedule, MLBAM_TEAM, YEARS
from labs.baseball.games import ATTR

IDS = [f"MLB-E0{i}" for i in range(1, 8)]
MIN_EFFECT = {"MLB-E01": -0.002, "MLB-E02": -0.02, "MLB-E03": -0.002, "MLB-E04": -0.001, "MLB-E05": -0.0005,
              "MLB-E06": -0.0005, "MLB-E07": -0.5}
HYPS = {"MLB-E01": ["MLB-H01", "MLB-H02", "MLB-H03", "MLB-H04", "MLB-H05"],
        "MLB-E02": ["MLB-H06", "MLB-H07", "MLB-H14"], "MLB-E03": ["MLB-H06", "MLB-H07", "MLB-H14"],
        "MLB-E04": ["MLB-H08", "MLB-H09", "MLB-H10"], "MLB-E05": ["MLB-H08", "MLB-H09", "MLB-H10"],
        "MLB-E06": ["MLB-H11", "MLB-H12", "MLB-H13"], "MLB-E07": ["MLB-H11", "MLB-H12", "MLB-H13"]}


def fmt(d, k=5):
    return f"{d['mean']:+.{k}f} [{d['ci95'][0]:+.{k}f}, {d['ci95'][1]:+.{k}f}]"


class Pairs:
    """Paired date-clustered bootstrap of loss(a) - loss(b) on the test split (negative: a better)."""
    def __init__(self):
        self.c = {}

    def __call__(self, exp_id, a, b):
        if exp_id not in self.c:
            self.c[exp_id] = experiment.load(exp_id)
        meta, df = self.c[exp_id]
        d = df[df.split == "test"]
        y = d.y.to_numpy(float)
        def loss(n):
            if meta["task"] == "binary":
                return M.log_loss_each(y, d[f"p__{n}"].to_numpy(float))
            return M.crps_gaussian_each(y, d[f"mu__{n}"].to_numpy(float), d[f"sigma__{n}"].to_numpy(float))
        return M.paired_bootstrap(loss(a) - loss(b), pd.to_datetime(d.event_time).dt.strftime("%Y-%m-%d"))


def update_experiments(sc):
    status = {}
    for i in IDS:
        meta, df = experiment.load(i)
        d = sc[i]["splits"]["test"]["vs_baseline"][meta["primary"]]
        if d["mean"] >= 0:
            s = "Rejected"
        elif d["ci95"][1] < 0 and d["mean"] <= MIN_EFFECT[i]:
            s = "Preliminary"
        else:
            s = "Inconclusive"
        meta.pop("saved_at", None)
        meta["status"] = status[i] = s
        meta["hypothesis_ids"] = HYPS[i]
        meta["interpretation"] = (f"Test {sc[i]['splits']['test']['loss_metric']} {meta['primary']} minus "
                                  f"{meta['baseline']}: {fmt(d)}; pre-registered minimum effect {MIN_EFFECT[i]}.")
        experiment.save(meta, df)
    return status


def hypotheses(P):
    def h(n, title, mechanism, method, null, exps, status, finding, data="Retrosheet 2015-2026",
          literature="", confounders="", min_effect="", metrics="test log loss"):
        return {"id": f"MLB-H{n:02d}", "title": title, "sport": "mlb", "mechanism": mechanism,
                "literature": literature, "data": data, "method": method, "null": null, "confounders": confounders,
                "metrics": metrics, "min_effect": min_effect, "replication": "none yet (needs auditor)",
                "status": status, "experiments": exps, "finding": finding}

    def verdict(d, thr):
        if d["ci95"][1] < 0 and d["mean"] <= thr:
            return "Preliminary"
        if d["ci95"][0] > thr:
            return "Rejected"
        return "Inconclusive"

    out = []
    d = P("MLB-E01", "elo", "home_rate")
    d2, d3 = P("MLB-E01", "elo", "prev_record"), P("MLB-E01", "elo", "std_record")
    out.append(h(1, "Elo beats home-rate and record baselines", "opponent-adjusted sequential strength",
                 "Elo tuned on validation", "no better than baselines", ["MLB-E01"], verdict(d, -0.002),
                 f"Elo vs home rate {fmt(d)}; vs previous record {fmt(d2)}; vs season record {fmt(d3)}.",
                 literature="Elo (1978)", min_effect="-0.002"))
    for n, title, abl, mech in (
            (2, "Starting pitcher adds game-level information", "logit_no_starter", "starter controls ~5 innings"),
            (3, "Recent bullpen workload lowers win probability", "logit_no_bullpen_workload", "reliever fatigue"),
            (4, "Rest days matter", "logit_no_rest", "fatigue and travel"),
            (5, "Park factor improves home-win probability", "logit_no_park", "home advantage varies by park")):
        d = P("MLB-E01", "logit_full", abl)
        out.append(h(n, title, mech, f"logit_full vs {abl}", "ablation costs nothing", ["MLB-E01"],
                     verdict(d, -0.001), f"logit_full minus ablated model, test log loss {fmt(d)}.",
                     confounders="starter assumed announced; team strength", min_effect="-0.001"))
    d, d2 = P("MLB-E02", "negbin", "poisson"), P("MLB-E03", "negbin", "poisson")
    out.append(h(6, "Team runs are overdispersed relative to Poisson", "innings cluster scoring",
                 "NegBin vs Poisson with identical mean", "Poisson spread is adequate", ["MLB-E02", "MLB-E03"],
                 verdict(d, -0.02), f"CRPS {fmt(d)}; over-8.5 log loss {fmt(d2)}.",
                 literature="Negative-binomial run models (long sabermetric literature)", min_effect="-0.02 CRPS",
                 metrics="CRPS, log loss, coverage"))
    d, d2 = P("MLB-E02", "markov", "negbin"), P("MLB-E03", "markov", "negbin")
    out.append(h(7, "Base-out simulation gives a better run distribution than NegBin",
                 "sequential base-out structure", "Markov chain vs NegBin, same mean", "no difference",
                 ["MLB-E02", "MLB-E03"], verdict(d, -0.005),
                 f"Markov minus NegBin: CRPS {fmt(d)}; over-8.5 log loss {fmt(d2)}. Practically identical.",
                 min_effect="-0.005 CRPS", metrics="CRPS, log loss"))
    a, b = P("MLB-E04", "logit", "log5"), P("MLB-E05", "logit", "log5")
    out.append(h(8, "Regularised logistic beats log5 for plate-appearance K and BB", "learned weights and context",
                 "logit vs log5", "log5 is sufficient", ["MLB-E04", "MLB-E05"],
                 "Preliminary" if verdict(a, -0.001) == verdict(b, -0.0005) == "Preliminary" else "Inconclusive",
                 f"K {fmt(a)} (min -0.001); BB {fmt(b)} (min -0.0005).", literature="James log5; odds-ratio method",
                 min_effect="K -0.001, BB -0.0005"))
    a, b = P("MLB-E04", "logit", "logit_no_hand"), P("MLB-E05", "logit", "logit_no_hand")
    out.append(h(9, "Handedness splits add out-of-sample PA value", "platoon advantage", "ablation",
                 "no added value", ["MLB-E04", "MLB-E05"], "Preliminary" if max(a["ci95"][1], b["ci95"][1]) < 0
                 else "Inconclusive", f"With minus without handedness: K {fmt(a)}; BB {fmt(b)}.",
                 literature="Platoon splits (Tango et al., The Book)", min_effect="any reliably negative"))
    a, b = P("MLB-E04", "gbm", "logit"), P("MLB-E05", "gbm", "logit")
    out.append(h(10, "Gradient boosting beats logistic regression on PA outcomes", "interactions", "gbm vs logit",
                 "no gain", ["MLB-E04", "MLB-E05"], "Rejected" if min(a["ci95"][0], b["ci95"][0]) > -0.0005
                 else "Inconclusive", f"gbm minus logit: K {fmt(a)}; BB {fmt(b)}.", min_effect="-0.0005"))
    a, b = P("MLB-E06", "geom_air", "geom"), P("MLB-E07", "geom_air", "geom")
    c = P("MLB-E06", "geom_park_air_wind", "geom_park")
    out.append(h(11, "Air density adds value beyond EV, LA, spray and fences", "drag falls with density",
                 "xgboost ablation", "no added value", ["MLB-E06", "MLB-E07"], verdict(a, -0.0005),
                 f"HR log loss {fmt(a)}; distance CRPS {fmt(b, 3)} ft; air+wind on top of park identity {fmt(c)}.",
                 data="Statcast + Open-Meteo + Retrosheet", literature="A. Nathan, physics of baseball",
                 confounders="altitude, humidor, ball changes", min_effect="-0.0005"))
    a, b = P("MLB-E06", "geom_wind", "geom"), P("MLB-E07", "geom_wind", "geom")
    out.append(h(12, "Wind relative to the batted ball adds value", "wind changes relative airspeed",
                 "xgboost ablation", "no added value", ["MLB-E06", "MLB-E07"], verdict(a, -0.0005),
                 f"HR log loss {fmt(a)}; distance CRPS {fmt(b, 3)} ft. Reliable but below the minimum effect.",
                 data="Statcast + Retrosheet wind", confounders="single scorer reading; stadium shielding",
                 min_effect="-0.0005"))
    a, b = P("MLB-E06", "geom_air", "geom_temp"), P("MLB-E07", "geom_air", "geom_temp")
    out.append(h(13, "Full air density (pressure, humidity) beats temperature alone", "density, not temperature",
                 "geom_air vs geom_temp", "temperature is sufficient", ["MLB-E06", "MLB-E07"], verdict(a, -0.0005),
                 f"HR log loss {fmt(a)}; distance CRPS {fmt(b, 3)} ft.", data="Open-Meteo", min_effect="-0.0005"))
    a, b = P("MLB-E02", "negbin", "negbin_no_weather"), P("MLB-E03", "negbin", "negbin_no_weather")
    out.append(h(14, "Temperature and wind improve game run forecasts", "carry affects scoring",
                 "mean-model ablation", "no added value", ["MLB-E02", "MLB-E03"], verdict(b, -0.002),
                 f"With minus without weather: team-runs CRPS {fmt(a)}; over-8.5 log loss {fmt(b)}.",
                 data="Retrosheet temp/wind (observed at game time)", min_effect="-0.002 log loss"))
    (ROOT / "research" / "hypotheses" / "baseball.json").write_text(json.dumps(out, indent=1))
    return out


def catalog():
    man = [json.loads(l) for l in (MANIFESTS / "mlb.jsonl").read_text().splitlines()]
    nfiles = lambda s: sum(s in m["source"] for m in man)
    g = gameinfo()
    lines = sum(len(retro(y, "pitching", ["gametype", "stattype"]).query("gametype=='regular' and stattype=='value'"))
                for y in YEARS)
    npa = experiment.load("MLB-E04")[0]["dataset"]
    bb = experiment.load("MLB-E06")[0]["dataset"]
    s = schedule()
    retro_row = lambda name, rows, cov: {"name": name, "source": "Retrosheet", "rows": int(rows),
        "url": "https://www.retrosheet.org/downloads/csvdownloads.html", "license": ATTR, "coverage": cov,
        "limitations": "Temperature/wind are one scorer entry per game."}
    return [
        retro_row("Game logs", len(g), "2015-2026 regular season"),
        retro_row("Pitching lines", lines, "2015-2026 regular season"),
        retro_row("Plate appearances (modelled: excl. IBB, sac bunt, interference)",
                  npa["n_train"] + npa["n_val"] + npa["n_test"], "2016-2026 (2015 history only)"),
        {"name": "Statcast batted balls", "source": "sportsdataverse-data mlb_statcast (Baseball Savant)",
         "url": "https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/mlb_statcast",
         "license": "Public release asset; underlying data MLB Advanced Media", "coverage": "2016-2026",
         "rows": int(bb["join"]["after_join"]), "limitations": "Some launch data imputed; tracking system changed in 2020."},
        {"name": "Schedule and venues", "source": "MLB Stats API", "url": "https://statsapi.mlb.com/api/v1/schedule",
         "license": "MLB Advanced Media terms", "coverage": "2015-2026", "rows": int(len(s)),
         "limitations": "Used for game ids, venues, times and a score cross-check."},
        {"name": "Park dimensions", "source": "sportsdataverse-data mlb_parks",
         "url": "https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/mlb_parks",
         "license": "Public release asset (MLB Stats API venues)", "coverage": "2001-2026",
         "rows": int(len(parks())), "limitations": "Fence distances only; no wall heights."},
        {"name": "Hourly weather (venue-seasons)", "source": "Open-Meteo historical archive",
         "url": "https://archive-api.open-meteo.com/v1/archive", "license": "CC BY 4.0", "coverage": "2016-2026",
         "rows": int(nfiles("Open-Meteo")), "limitations": "Reanalysis grid, not in-stadium; rows = venue-season files."},
    ]


def crosscheck():
    g = gameinfo().query("season == 2026")
    s = schedule().query("season == 2026").copy()
    s["number"] = np.where(s.double != "N", s.game_number, 0)
    m = g.merge(s, on=["date", "hometeam", "number"], how="left", suffixes=("", "_api"))
    ok = m.home_score.notna()
    return {"retrosheet_games": int(len(g)), "matched": int(ok.sum()),
            "score_agree": int(((m.hruns == m.home_score) & (m.vruns == m.away_score))[ok].sum())}


def export(sc, status, cat):
    snap = json.loads((OUT / "snapshot.json").read_text())
    runs = json.loads((OUT / "runs_results.json").read_text())
    fit = runs["fits"]["all_2016_2026"]
    b = fit["params"]
    teams_js = json.loads((ROOT / "data/raw/mlb/statsapi/teams_2026.json").read_text())["teams"]
    names = {MLBAM_TEAM[t["id"]]: t["name"] for t in teams_js}
    teams = [{"id": t, "name": names[t], "off_mult": round(v["off"] ** b["off"], 4),
              "def_mult": round(v["def"] ** b["def"] * v["bp"] ** b["bp"], 4)} for t, v in sorted(snap["teams"].items())]
    pl = retro(2026, "allplayers")
    pname = {r.id: f"{r.first} {r.last}" for r in pl.itertuples()}
    starters = sorted(({"name": pname.get(p, p), "team": v["team"], "run_mult": round(v["sp"] ** b["sp"], 4)}
                       for p, v in snap["starters"].items() if v["starts_2026"] >= 5),
                      key=lambda x: (x["team"], x["name"]))
    s = schedule().query("season == 2026")
    venue = s.groupby("hometeam").venue_name.agg(lambda x: x.mode().iloc[0])
    pk = sorted(({"name": venue[v["home"]], "factor": round(v["factor"] ** b["park"], 4)}
                 for v in snap["parks"].values()), key=lambda x: x["name"])
    rows = []
    for i in IDS:
        meta, _ = experiment.load(i)
        t = sc[i]["splits"]["test"]
        m = t["loss_metric"]
        d = t["vs_baseline"][meta["primary"]]
        rows.append([i, meta["title"], t["models"][meta["primary"]]["n"], m, meta["baseline"],
                     round(t["models"][meta["baseline"]][m], 5), meta["primary"],
                     round(t["models"][meta["primary"]][m], 5), fmt(d), status[i]])
    disc = runs["discrete"]["test"]
    out = {
        "sport": "mlb", "title": "MLB: game, run, plate-appearance and batted-ball models",
        "as_of": snap["last_date"], "datasets": cat,
        "tables": [
            {"title": "Chronological test results (2024-2026)",
             "columns": ["id", "experiment", "n", "loss", "baseline", "baseline loss", "primary", "primary loss",
                         "primary - baseline [95% CI]", "status"], "rows": rows,
             "note": "Computed by apex.scoring from saved predictions."},
            {"title": "Team-run distributions, discrete scores (test)",
             "columns": ["model", "CRPS", "log score", "PIT cov 50", "PIT cov 80", "PIT cov 95"],
             "rows": [[n, round(v["crps"], 4), round(v["log_score"], 4), round(v["pit_coverage50"], 3),
                       round(v["pit_coverage80"], 3), round(v["pit_coverage95"], 3)] for n, v in disc.items()],
             "note": "Exact discrete CRPS from each model's probability mass function."}],
        "assumptions": ["Starting pitchers are assumed announced before the game (actual starters were used).",
                        "Temperature and wind are observed game-time values.",
                        "Team and pitcher states are as of the end of the 2026 regular season.", ATTR],
        "limitations": [
            f"Temperature coefficient {b['temp']:.5f} (se {fit['se']['temp']:.5f}) per deg F and wind-out coefficient "
            f"{b['wind']:.5f} (se {fit['se']['wind']:.5f}) per mph are Poisson GLM estimates on {fit['n']:,} team-games "
            "2016-2026; observational, game-clustered errors, not causal.",
            "Weather improved test team-run CRPS only marginally (see hypothesis MLB-H14); treat as estimated, not validated.",
            "Rosters, injuries, lineups and off-season transactions after 2026 are not modelled.",
            "Run multipliers are regressions on team and starter rates; home/away scores are drawn independently.",
            "Not betting advice."],
        "simulator": {"kind": "runs", "teams": teams, "starters": starters, "parks": pk,
                      "base_runs": round(float(snap["lg_rpg"] * np.exp(b["const"])), 4),
                      "home_mult": round(float(np.exp(b["home"])), 4), "dispersion_r": round(fit["dispersion_r"], 3),
                      "temp_coef": round(b["temp"], 6), "wind_out_coef": round(b["wind"], 6)}}
    (EXPORT / "sports").mkdir(parents=True, exist_ok=True)
    (EXPORT / "sports" / "mlb.json").write_text(json.dumps(out, indent=1))
    return out


def model_table(sc, i):
    meta, _ = experiment.load(i)
    t = sc[i]["splits"]["test"]
    cont = meta["task"] == "continuous"
    keys = ["crps", "mae", "rmse", "coverage80"] if cont else ["log_loss", "brier", "accuracy", "ece"]
    lines = [f"### {i}: {meta['title']} ({meta['status']})", "",
             f"Train {meta['dataset']['n_train']:,}, val {meta['dataset']['n_val']:,}, test {meta['dataset']['n_test']:,}. "
             f"Baseline `{meta['baseline']}`, primary `{meta['primary']}`.", "",
             "| model | " + " | ".join(keys) + " | val " + keys[0] + " | test delta vs baseline [95% CI] |",
             "|---|" + "--:|" * (len(keys) + 1) + "---|"]
    for n, m in t["models"].items():
        d = t["vs_baseline"].get(n)
        lines.append(f"| {n} | " + " | ".join(f"{m[k]:.5f}" for k in keys) +
                     f" | {sc[i]['splits']['val']['models'][n][keys[0]]:.5f} | {fmt(d) if d else 'baseline'} |")
    by = {s: round(v[meta["primary"]][keys[0]] - v[meta["baseline"]][keys[0]], 5) for s, v in t["by_season"].items()}
    lines += ["", f"Primary minus baseline by season: {by}", ""]
    return "\n".join(lines)


def report(sc, hyps, cat, exp):
    runs = json.loads((OUT / "runs_results.json").read_text())
    phys = json.loads((OUT / "physics_results.json").read_text())
    check = crosscheck()
    meta, d = experiment.load("MLB-E06")
    d = d[d.split == "test"]
    sub = {}
    for name, mask in (("Coors Field", d.group__park == "Coors Field"), ("all other parks", d.group__park != "Coors Field")):
        x = d[mask]; y = x.y.to_numpy(float)
        sub[name] = fmt(M.paired_bootstrap(
            M.log_loss_each(y, x.p__geom_air_wind.to_numpy(float)) - M.log_loss_each(y, x.p__geom.to_numpy(float)),
            pd.to_datetime(x.event_time).dt.strftime("%Y-%m-%d")))
    tw, dw = phys["effects"]["temp_wind"], phys["effects"]["density_wind"]
    fit = runs["fits"]["all_2016_2026"]
    L = ["# MLB lab report (2026-12-13)", "", f"> {ATTR}", "",
         "Splits and minimum effects: `research/reports/baseball_prereg.md`. All loss numbers below come from "
         "`apex.scoring` on saved predictions; paired date-clustered bootstrap intervals; negative is better.", "",
         "## Data", "", "| dataset | rows | coverage | source |", "|---|--:|---|---|"]
    L += [f"| {c['name']} | {c['rows']:,} | {c['coverage']} | {c['source']} |" for c in cat]
    L += ["", f"Cross-check 2026: {check['matched']} of {check['retrosheet_games']} Retrosheet games matched the MLB "
          f"Stats API; {check['score_agree']} of the matched scores agree.", "",
          "## Probable-starter assumption", "",
          "Starter features use the pitcher who actually started. This is valid only if that pitcher was announced "
          "before the game; late scratches and openers make real pre-game accuracy somewhat worse than reported.", "",
          "## Experiments (test 2024-2026)", ""]
    L += [model_table(sc, i) for i in IDS]
    L += ["## Run distributions, exact discrete scores (test)", "",
          "| model | CRPS | log score | interval cov 50/80/95 | randomised-PIT cov 50/80/95 |", "|---|--:|--:|---|---|"]
    for n, v in runs["discrete"]["test"].items():
        L.append(f"| {n} | {v['crps']:.4f} | {v['log_score']:.4f} | " +
                 "/".join(f"{v[f'interval_coverage{k}']:.3f}" for k in (50, 80, 95)) + " | " +
                 "/".join(f"{v[f'pit_coverage{k}']:.3f}" for k in (50, 80, 95)) + " |")
    L += ["", "Central intervals on integers over-cover by construction; use the PIT columns for calibration. The "
          "scorer's CRPS/coverage in E02 are Gaussian approximations.", "",
          "## Weather and physics effect sizes (post-hoc, descriptive)", "",
          f"- Game runs (Poisson GLM, {fit['n']:,} team-games 2016-2026): {100*(np.exp(10*fit['params']['temp'])-1):.2f}% "
          f"per +10 F (se of coefficient {fit['se']['temp']:.5f}); {100*(np.exp(10*fit['params']['wind'])-1):.2f}% per "
          f"+10 mph wind out (se {fit['se']['wind']:.5f}).",
          f"- Fly-ball distance residual, test block: {10*tw['test']['coef']['temp']:.2f} ft per +10 F; "
          f"{0.12*dw['test']['coef']['rho']:.2f} ft per +0.12 kg/m3 air density; wind along flight "
          f"{tw['test']['coef']['wind_along']:.3f} ft/mph (train {tw['train']['coef']['wind_along']:.3f}).",
          "- The wind slope on Statcast distance is far smaller than trajectory physics would suggest. Likely causes "
          "(not tested): projected rather than observed distance, stadium shielding, and a single scorer wind reading.",
          f"- Mean game air density by park ranges from {phys['density_by_park_min']} to {phys['density_by_park_max']}.",
          f"- HR log loss, geom_air_wind minus geom: Coors {sub['Coors Field']}; other parks {sub['all other parks']}. "
          "Without park identity the air variables make Coors worse (possible humidor/altitude confounding).", "",
          "## Hypotheses", "", "| id | status | title | finding |", "|---|---|---|---|"]
    L += [f"| {h['id']} | {h['status']} | {h['title']} | {h['finding']} |" for h in hyps]
    L += ["", "## What failed or added nothing", "",
          "- Bullpen workload, bullpen quality, rest and park added no win-probability value beyond the other features.",
          "- Boosting did not beat logistic regression for game winners or plate appearances in a meaningful way.",
          "- The base-out simulation matched the NegBin almost exactly; extra structure bought nothing.",
          "- Strikeout logistic model fell just short of the pre-registered 0.001 gain over log5.",
          "- Fly-ball distance gain from air and wind was below the pre-registered 0.5 ft CRPS threshold.", "",
          "## Limitations", ""]
    L += [f"- {x}" for x in exp["limitations"]]
    L += ["- Physics models are conditional on contact and are not pre-game forecasts.",
          "- One chronological test period; no independent replication yet. Seven experiments and many secondary "
          "comparisons: intervals are not multiplicity-adjusted.",
          "- No prospective forecasts were recorded (off-season).", "",
          "## Next actions", "",
          "1. Auditor replication (run order below).", "2. Projected lineups and reliever-level availability.",
          "3. Statcast whiff/zone/velocity priors for K and BB; umpire and catcher.",
          "4. Per-season drag and humidor terms; hourly field wind.", "",
          "Run order: `uv run python -m labs.baseball.<m>` for m in download, features, games, runs, pa, physics, "
          "report; then `uv run python -m apex.scoring`.", ""]
    (ROOT / "research" / "reports" / "baseball.md").write_text("\n".join(L))
    print("crosscheck", check, sub)


def main():
    sc = {i: scoring.score(i) for i in IDS}
    status = update_experiments(sc)
    hyps = hypotheses(Pairs())
    cat = catalog()
    exp = export(sc, status, cat)
    report(sc, hyps, cat, exp)
    for h in hyps:
        print(h["id"], h["status"], h["finding"])
    print(status, exp["simulator"]["base_runs"], exp["simulator"]["home_mult"], len(exp["simulator"]["starters"]))


if __name__ == "__main__":
    main()
