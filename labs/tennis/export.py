"""Write research/hypotheses/tennis.json and artifacts/export/sports/tennis.json from saved results.

Run: uv run python -m labs.tennis.export
"""
import json
import pickle

import numpy as np
import pandas as pd

from apex import EXPORT, MANIFESTS, PROCESSED, RAW, ROOT, experiment, metrics as M, scoring

AS_OF = "2026-12-13"
TOURS = (("ATP", "TEN-E01", "TEN-E03", "TEN-E05", "TEN-E07", "TEN-E09"),
         ("WTA", "TEN-E02", "TEN-E04", "TEN-E06", "TEN-E08", "TEN-E10"))


def delta(eid, model, ref):
    """Test loss(model) - loss(ref), date-clustered bootstrap (negative = model better)."""
    _, d = experiment.load(eid)
    d = d[d.split == "test"]
    y = d.y.to_numpy(float)
    diff = M.log_loss_each(y, d[f"p__{model}"].to_numpy()) - M.log_loss_each(y, d[f"p__{ref}"].to_numpy())
    return M.paired_bootstrap(diff, pd.to_datetime(d.event_time).dt.strftime("%Y-%m-%d").to_numpy())


def fmt(tour, b, unit="log loss"):
    return f"{tour} test {unit} difference {b['mean']:+.4f} (95% CI {b['ci95'][0]:+.4f} to {b['ci95'][1]:+.4f})"


def status_gain(bs, min_gain):
    """bs: deltas where negative means the hypothesised addition helps."""
    if all(b["ci95"][1] < 0 and -b["mean"] >= min_gain for b in bs):
        return "Preliminary"
    if all(-b["ci95"][0] < min_gain for b in bs):
        return "Rejected"
    return "Inconclusive"


def hypotheses():
    iid = json.loads((ROOT / "labs" / "tennis" / "results_iid.json").read_text())
    base = {"sport": "tennis", "replication": "ATP and WTA run separately; independent audit pending",
            "data": "TennisMyLife ATP/WTA match files 2000-2026; Match Charting Project points",
            "confounders": "Selection into late rounds, unreported injuries, tournament-start dates only"}
    out = []

    def add(n, title, mech, lit, method, null, metrics, min_effect, status, exps, finding):
        out.append({"id": f"TEN-H{n:02d}", "title": title, "mechanism": mech, "literature": lit, "method": method,
                    "null": null, "metrics": metrics, "min_effect": min_effect, "status": status,
                    "experiments": exps, "finding": finding, **base})

    def compare(n, title, mech, lit, model, ref, idx, min_gain=0.001):
        rows = [(t[0], t[idx], delta(t[idx], model, ref)) for t in TOURS]
        add(n, title, mech, lit, f"Chronological test comparison of {model} vs {ref}", "No difference in log loss",
            "log loss", min_gain, status_gain([r[2] for r in rows], min_gain), [r[1] for r in rows],
            "; ".join(fmt(t, b) for t, _, b in rows))

    compare(1, "Elo beats the official ranking", "Elo weights opponent strength and recency", "Kovalchik 2016",
            "elo", "rank", 1, 0.003)
    compare(2, "Blending surface Elo improves on overall Elo", "Surface-specific skill", "Sackmann surface Elo",
            "blend_elo", "elo", 1, 0.003)
    compare(3, "Multivariate model beats Elo", "Complementary pre-match information", "Kovalchik 2016",
            "logit", "elo", 1, 0.003)
    for n, group, title, mech, lit in (
            (4, "form", "Recent form adds information", "Short-run level shifts", "Folklore; Klaassen & Magnus 2001"),
            (5, "fatigue", "Recent workload lowers win probability", "Physical fatigue", "Workload literature"),
            (6, "rest", "Rest and layoffs matter", "Rust or recovery after absence", "Workload literature"),
            (7, "age", "Age adds information beyond ratings", "Ratings lag development and decline",
             "Age-curve literature"),
            (8, "h2h", "Head-to-head record adds information", "Style matchups", "Folklore"),
            (14, "serve_return", "Serve/return ratings add to win/loss ratings", "Points carry more information "
             "than match results", "Barnett & Clarke 2005"),
            (15, "surface", "Surface-specific features add information", "Surface-specific skill",
             "Surface Elo practice")):
        rows = [(t[0], t[1], delta(t[1], "logit", f"logit_no_{group}")) for t in TOURS]
        add(n, title, mech, lit, "Leave-one-group-out ablation of the logistic model (threshold set with the "
            "ablation, not in the pre-registration)", "Removing the group does not change log loss", "log loss",
            0.001, status_gain([r[2] for r in rows], 0.001), [r[1] for r in rows],
            "; ".join(fmt(t, b) for t, _, b in rows) + " (full minus ablated)")
    compare(9, "Point-level Markov model beats blended Elo on match winners", "Hierarchical structure of scoring",
            "Barnett & Clarke 2005; Klaassen & Magnus 2003", "markov", "blend_elo", 2, 0.003)
    compare(13, "Gradient boosting beats logistic regression", "Non-linear interactions", "Sipko 2015",
            "gbm", "logit", 1, 0.003)

    # totals
    finds, stats, exps = [], [], []
    for t in TOURS:
        _, d = experiment.load(t[3])
        d = d[d.split == "test"]
        y = d.games.to_numpy() if "games" in d else d.y.to_numpy(float)
        c = {n: M.crps_gaussian_each(y, d[f"mu__{n}"].to_numpy(), d[f"sigma__{n}"].to_numpy())
             for n in ("empirical", "markov_sr")}
        b = M.paired_bootstrap(c["markov_sr"] - c["empirical"],
                               pd.to_datetime(d.event_time).dt.strftime("%Y-%m-%d").to_numpy())
        stats.append(b)
        finds.append(fmt(t[0], b, "Gaussian CRPS (games)"))
        exps += [t[3], t[4]]
    add(10, "Markov serve/return model gives better total-games distributions than history",
        "Serve dominance drives set length", "Barnett & Clarke 2005",
        "Predictive distribution of total games and deciding sets", "No better than surface x best-of history",
        "CRPS, coverage, log loss", 0.05, status_gain(stats, 0.05), exps, "; ".join(finds))

    for n, key, title, mech in ((11, "momentum", "Momentum: winning a serve point raises the next",
                                 "Psychological carry-over or hot hand"),
                                (12, "break_point", "Servers underperform on break points",
                                 "Pressure")):
        res = [(t[0], t[5], iid[t[0].lower()]["test_effects"][key]) for t in TOURS]

        def one(e):
            half = (e["null_ci95"][1] - e["null_ci95"][0]) / 2
            outside = abs(e["effect"]) > half
            if outside and abs(e["effect"]) >= 0.01:
                return "Preliminary"
            return "Rejected" if abs(e["effect"]) + half < 0.01 else "Inconclusive"

        sts = {one(e) for _, _, e in res}
        add(n, title, mech, "Klaassen & Magnus 2001",
            "Permutation test within match x server" if key == "momentum" else "iid game-simulation null",
            "Points are iid given server and match", "percentage points", 0.01,
            sts.pop() if len(sts) == 1 else "Inconclusive", [r[1] for r in res],
            "; ".join(f"{t} test effect {100 * e['effect']:+.2f} pp (null 95% "
                      f"{100 * e['null_ci95'][0]:+.2f} to {100 * e['null_ci95'][1]:+.2f}, p={e['p']:.3f})"
                      for t, _, e in res))
    out.sort(key=lambda h: h["id"])
    f = ROOT / "research" / "hypotheses" / "tennis.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, indent=1))
    return out


def simulator(n_players=100):
    surfaces = ["Hard", "Clay", "Grass"]
    players, mus = [], {}
    for tour in ("atp", "wta"):
        with open(PROCESSED / "tennis" / f"{tour}_state.pkl", "rb") as f:
            s = pickle.load(f)
        mus[tour] = s["mu"]
        active = [(k, v) for k, v in s["players"].items()
                  if v["date"] >= pd.Timestamp("2026-06-01") and v["rank"] == v["rank"]]
        for key, v in sorted(active, key=lambda kv: kv[1]["rank"])[:n_players]:
            def dev(kind, surf):
                return s["sr_state"].get((kind, key), [0])[0] + s["sr_state"].get((kind, key, surf), [0])[0]
            players.append({"name": v["name"], "tour": tour.upper(),
                            "serve": {x: round(float(dev("s", x)), 4) for x in surfaces},
                            "return": {x: round(float(dev("r", x)), 4) for x in surfaces},
                            "rank_at_last_match": int(v["rank"]), "last_match_week": f"{v['date']:%Y-%m-%d}"})
    # The simulator contract has one tour mean per surface but the tours differ by several points, so each
    # tour's offset from the pooled mean is folded into its players' serve deviations.
    # Adding one constant to every serve AND return value of a tour leaves every matchup unchanged, so the
    # arbitrary level is removed for readability (mean listed returner = 0).
    for tour in ("ATP", "WTA"):
        for x in surfaces:
            c = float(np.mean([p["return"][x] for p in players if p["tour"] == tour]))
            for p in players:
                if p["tour"] == tour:
                    p["serve"][x] -= c
                    p["return"][x] = round(p["return"][x] - c, 4)
    pooled = {x: (mus["atp"][x] + mus["wta"][x]) / 2 for x in surfaces}
    for p in players:
        for x in surfaces:
            p["serve"][x] = round(p["serve"][x] + float(mus[p["tour"].lower()][x] - pooled[x]), 4)
    return {"kind": "tennis", "surfaces": surfaces, "tour_spw": {x: round(float(v), 4) for x, v in pooled.items()},
            "players": players}


def rows_in(pattern):
    return int(sum(len(pd.read_csv(f, usecols=[0], on_bad_lines="skip", encoding_errors="replace",
                                   low_memory=False)) for f in sorted((RAW / "tennis").glob(pattern))))


def main():
    hyps = hypotheses()
    board = {r["id"]: r for r in scoring.build_leaderboard() if r["id"].startswith("TEN-")}
    main_rows = []
    for i, r in sorted(board.items()):
        d, loss = r["delta_test"], r["scores"]["test"]["loss_metric"]
        main_rows.append([i, r["title"], r["primary_test"]["n"], loss, r["baseline"],
                          round(r["baseline_test"][loss], 4), r["primary"], round(r["primary_test"][loss], 4),
                          round(d["mean"], 4), f"{d['ci95'][0]:+.4f} to {d['ci95'][1]:+.4f}", r["status"]])
    models = ("rank", "elo", "surface_elo", "blend_elo", "logit", "gbm")
    win_rows = [[t[0], n, round(v["log_loss"], 4), round(v["brier"], 4), round(v["accuracy"], 4), round(v["ece"], 4)]
                for t in TOURS for n in models for v in [board[t[1]]["scores"]["test"]["models"][n]]]
    dist = json.loads((ROOT / "labs" / "tennis" / "results_distribution.json").read_text())
    dist_rows = [[tour.upper(), n, round(v["crps_discrete"], 3), round(v["coverage50"], 3),
                  round(v["coverage80"], 3), round(v["coverage95"], 3)]
                 for tour, s in dist.items() for n, v in s["test"].items()]
    export = {
        "sport": "tennis", "title": "Tennis: point-to-match forecasting", "as_of": AS_OF,
        "datasets": [
            {"name": "ATP and WTA match results with serve statistics", "source": "TennisMyLife",
             "url": "https://stats.tennismylife.org/tennis-match-database",
             "license": "Personal, educational, non-commercial research only; no commercial use or raw "
                        "redistribution",
             "rows": rows_in("tmlweb/[aw]t[pa]_20*.csv"), "coverage": "2000 to 2026-12-13",
             "limitations": "Third-party compilation; tournament start dates only; WTA minutes missing "
                            "before 2016."},
            {"name": "Match Charting Project points", "source": "Jeff Sackmann / Tennis Abstract volunteers",
             "url": "https://github.com/JeffSackmann/tennis_MatchChartingProject", "license": "CC BY-NC-SA 4.0",
             "rows": rows_in("mcp/charting-*-points-*.csv"), "coverage": "charted matches to 2026-11",
             "limitations": "Volunteer sample, not random."},
            {"name": "Sackmann archive mirror (integrity cross-check only)", "source": "Aneeshers mirror",
             "url": "https://github.com/Aneeshers/tennis-sackmann-archive", "license": "CC BY-NC-SA 4.0",
             "rows": rows_in("mirror/*.csv"), "coverage": "2000 to 2026-05",
             "limitations": "Unofficial mirror; upstream repositories return 404."},
        ],
        "tables": [
            {"title": "Pre-registered experiments (test 2024-2026)",
             "columns": ["id", "experiment", "n", "loss", "baseline", "baseline loss", "primary", "primary loss",
                         "delta", "95% CI", "status"], "rows": main_rows,
             "note": "Negative delta means the primary model is better. Authors' statuses; not audited."},
            {"title": "Match-winner models (test)",
             "columns": ["tour", "model", "log loss", "Brier", "accuracy", "ECE"], "rows": win_rows,
             "note": "Computed by apex.scoring."},
            {"title": "Total-games distributions (test, exact discrete scores)",
             "columns": ["tour", "model", "CRPS", "50% cover", "80% cover", "95% cover"], "rows": dist_rows,
             "note": "Coverage uses randomised PIT; completed standard-format matches."},
            {"title": "Hypotheses", "columns": ["id", "title", "status", "finding"],
             "rows": [[h["id"], h["title"], h["status"], h["finding"]] for h in hyps], "note": ""},
        ],
        "assumptions": [
            "Points are independent with a fixed serve-win probability per player and match.",
            "P(A wins point on serve) = tour_spw + serve_A - return_B.",
            "tour_spw is the mean of the ATP and WTA levels; each tour's offset is inside serve deviations, so "
            "only same-tour matchups are meaningful.",
        ],
        "limitations": [
            "The simulator uses the Markov serve/return model, which is less accurate on match winners than the "
            "logistic model (see experiments TEN-E01 to E04).",
            "Raw Markov probabilities are overconfident: on test, forecasts above 90% won "
            + " and ".join(f"{100 * scoring.score(t[2])['splits']['test']['calibration']['markov'][-1]['freq']:.0f}% "
                          f"({t[0]})" for t in TOURS) + " of the time.",
            "No injuries, fitness, weather or off-season changes; ratings stop at the last 2026 match.",
            "Non-commercial research use only; not betting advice.",
        ],
        "simulator": simulator(),
    }
    out = EXPORT / "sports" / "tennis.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(export, indent=1, allow_nan=False, default=float))
    for r in main_rows:
        print(r)
    for h in hyps:
        print(h["id"], h["status"], "|", h["finding"])
    for r in win_rows + dist_rows:
        print(r)
    sim = export["simulator"]
    print(sim["tour_spw"], len(sim["players"]), [p["name"] for p in sim["players"][:6]])


if __name__ == "__main__":
    main()
