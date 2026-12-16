"""Generate SYNTHETIC demonstration data for the APEX Intelligence Terminal (examples/demo_data/).

Nothing here is real: teams, players, forecasts, outcomes and scores are drawn from a seeded random generator.
The output mirrors the layout and schemas the terminal reads from the real repository
(artifacts/ledger, artifacts/export, research/, data/manifests) so the app can run with APEX_DEMO=1.

    uv run python ops/release/make_demo_data.py            # writes examples/demo_data/
    uv run python ops/release/make_demo_data.py --out DIR   # elsewhere

Deterministic: same seed, same bytes. The terminal's clock is frozen at REFERENCE_TIME in demo mode
(see DEMO_MANIFEST.json), so the synthetic upcoming events stay upcoming.
Dependencies: standard library and numpy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

SEED = 20261215
REFERENCE_TIME = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)
SYN = "SYNTHETIC DEMONSTRATION DATA - not real forecasts"
ZERO = "0" * 64

NBA_TEAMS = ["Harbor City Lanterns", "Ridgeview Foxes", "Copper Bay Herons", "Northgate Wolves", "Lake Orrin Pilots", "Saltmarsh Kites",
             "Stonefield Rams", "Vale Hollow Comets", "Eastmere Anchors", "Pinecrest Otters", "Dunmore Falcons", "Quarry Hill Bears",
             "Westbrook Sparks", "Marlow Heights Owls", "Tidewater Pikes", "Glenrock Stags"]
NCAAM_TEAMS = ["Alder State Cardinals", "Bexley Tech Hornets", "Calder College Pines", "Dorset A&M Mustangs", "Elmwood University Bobcats",
               "Fenwick State Rovers", "Garnet Valley Lions", "Holloway College Terns", "Ironwood Tech Badgers", "Juniper State Colts",
               "Kestrel University Hawks", "Larch Hill Foxes"]
NFL_TEAMS = ["Aldergate", "Bayshore", "Cinder Falls", "Dunmoor", "Eastfield", "Fairhaven", "Granite Peak", "Highmere"]
PLAYERS = ["Orin Valtek", "Dax Melrose", "Tavian Holt", "Rhys Ondrak", "Kellan Brask", "Joren Pike", "Maddox Veil", "Iven Sorrel", "Corin Dray",
           "Basil Quenton", "Ezra Loughton", "Fenn Haldor", "Gideon Marsh", "Hollis Crane", "Ansel Rook", "Brannon Tull", "Cassius Fenn",
           "Dorian Wick", "Emeric Stroud", "Flynn Garrity", "Harlan Voss", "Isak Bellamy", "Jory Castellan", "Kiran Dole", "Lowell Teague",
           "Merrick Sol", "Niall Ferris", "Osric Vane", "Perrin Aldous", "Quill Henner", "Roan Calloway", "Silas Ward"]
TENNIS = ["Mara Voskuil", "Elin Tarrow", "Juno Hartwell", "Sasha Brenner", "Ilka Dorrance", "Petra Quill", "Nadia Ferro", "Corra Lindgren",
          "Tilda Maren", "Yara Holloway", "Wren Castell", "Odette Marsh"]

MODELS = {
    "nba": [("demo-nba-v2.0", "DEMO-E01", 0.55), ("demo-nba-v2.1", "DEMO-E02", 0.40)],
    "ncaam": [("demo-ncaam-v2.0", "DEMO-E03", 0.55)],
    "nfl": [("demo-nfl-v2.0", "DEMO-E05", 0.55)],
    "tennis": [("demo-tennis-v2.0", "DEMO-E07", 0.55)],
}
LAB = {"nba": "basketball", "ncaam": "basketball", "nfl": "football", "tennis": "tennis"}
NORM = math.sqrt(2)


def cdf(z):
    return 0.5 * (1 + math.erf(z / NORM))


def iso(t):
    return t.isoformat()


def r(x, d=2):
    return round(float(x), d)


def dumps(o, **kw):
    return json.dumps(o, sort_keys=True, **kw)


def chain(path: Path, records: list[dict]) -> list[dict]:
    """Write records as a hash chain exactly as apex.ledger does: sha256 of json.dumps(record minus hash, sort_keys=True)."""
    prev, out = ZERO, []
    lines = []
    for i, rec in enumerate(records):
        rec = {**rec, "seq": i, "prev_hash": prev}
        h = hashlib.sha256(dumps(rec).encode()).hexdigest()
        rec["hash"] = h
        prev = h
        out.append(rec)
        lines.append(dumps(rec))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return out


def write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")


class Gen:
    def __init__(self):
        self.rng = np.random.default_rng(SEED)
        self.forecasts: list[dict] = []
        self.outcomes: list[dict] = []
        self.rating = {t: float(self.rng.normal(0, 5)) for t in NBA_TEAMS + NCAAM_TEAMS + NFL_TEAMS}

    # ---- events -------------------------------------------------------------------------------------------------
    def game(self, sport, teams, idx, start, scored):
        rng = self.rng
        h, a = rng.choice(len(teams), 2, replace=False)
        home, away = teams[h], teams[a]
        scale = {"nba": 1.0, "ncaam": 1.4, "nfl": 1.1}[sport]
        sd = {"nba": 12.5, "ncaam": 11.5, "nfl": 13.2}[sport]
        total_mu = {"nba": 224.0, "ncaam": 143.0, "nfl": 45.5}[sport]
        true_margin = (self.rating[home] - self.rating[away]) * scale * 0.6 + {"nba": 2.5, "ncaam": 3.5, "nfl": 2.0}[sport]
        eid = f"demo-{sport}-{idx:03d}"
        desc = f"{away} at {home}"
        recs = []
        versions = MODELS[sport]
        for vi, (version, exp, noise) in enumerate(versions):
            n = noise * (0.85 if vi else 1.0)
            vintages = [(24, "T-24h"), (6, "T-6h")] if vi == 0 else [(6, "T-6h")]
            for hours, hz in vintages:
                gen_at = min(start - timedelta(hours=hours), REFERENCE_TIME - timedelta(minutes=40 + 25 * vi + (0 if hours == 6 else 5)))
                gen_at = gen_at.replace(microsecond=0)
                mm = true_margin + rng.normal(0, 2.2 * n * 2) * (1.0 if hours == 24 else 0.7)
                p = cdf(mm / sd)
                alt = {"elo_baseline": r(min(0.97, max(0.03, p + rng.normal(0, 0.04))), 4),
                       "ridge_margin_implied": r(min(0.97, max(0.03, p + rng.normal(0, 0.03))), 4)}
                recs.append({
                    "assumptions": ["Gaussian margin and total (synthetic)", "Schedule and venue are fictional"],
                    "data_completeness": f"{SYN}. No real games, teams or players are represented.",
                    "description": desc,
                    "distribution": {"margin_mean": r(mm), "margin_q05": r(mm - 1.645 * sd), "margin_q95": r(mm + 1.645 * sd), "margin_sd": sd,
                                     "p_home": r(p, 4), "total_mean": r(total_mu + rng.normal(0, 4 * (1 if sport != "nfl" else 0.4))), "total_sd": r(sd * (1.4 if sport != "nfl" else 1.0))},
                    "event_id": eid, "event_start": iso(start), "experiment_id": exp,
                    "factors": {"alternative_p_home": alt, "synthetic": True},
                    "generated_at": iso(gen_at), "horizon": hz, "information_cutoff": iso(gen_at - timedelta(seconds=40)),
                    "kind": "game", "lab": LAB[sport],
                    "limitations": [SYN, f"{exp}: synthetic experiment, unaudited", "Research forecast, not betting advice"],
                    "missing_information": ["everything real: this record was generated by ops/release/make_demo_data.py"],
                    "model_version": version, "sport": sport,
                })
        if scored:
            margin = int(round(true_margin + rng.normal(0, sd)))
            total = int(round(total_mu + rng.normal(0, sd * 1.2)))
            hs, as_ = (total + margin) // 2, total - (total + margin) // 2
            self.outcomes.append({"event_id": eid, "outcome": {"home_score": int(hs), "away_score": int(as_)},
                                  "recorded_at": iso(start + timedelta(hours=3)), "source": "synthetic-demo-generator"})
        self.forecasts += recs
        return eid, home, away, start, true_margin

    def players(self, sport, eid, home, away, start, gen_at, version, exp, names):
        rng = self.rng
        for team, opp in ((home, away), (away, home)):
            for k in range(4 if sport == "nba" else 3):
                name = names[(len(self.forecasts) + k) % len(names)]
                if sport == "nba":
                    mins = float(np.clip(rng.normal(30, 5), 14, 38))
                    stats = {"pts": rng.gamma(2.6, mins / 2.6 * 0.55, 4000), "reb": rng.gamma(2.2, mins / 2.2 * 0.2, 4000),
                             "ast": rng.gamma(2.0, mins / 2.0 * 0.16, 4000), "min": np.clip(rng.normal(mins, 4.2, 4000), 0, 46)}
                else:
                    stats = {"pass_yds": rng.gamma(9, 26, 4000), "rush_yds": rng.gamma(2.2, 20, 4000), "snaps": np.clip(rng.normal(60, 8, 4000), 0, 85)}
                dist = {}
                for s, v in stats.items():
                    qs = np.quantile(v, [.05, .1, .25, .5, .75, .9, .95])
                    dist[s] = {"mean": r(v.mean()), **{k_: r(q, 1 if s == "min" else 2 if sport == "nfl" else 0)
                                                    for k_, q in zip(["q05", "q10", "q25", "q50", "q75", "q90", "q95"], qs)}}
                dist["p_play"] = r(float(np.clip(rng.normal(0.95, 0.05), 0.5, 0.999)), 4)
                self.forecasts.append({
                    "assumptions": ["Stat quantiles are conditional on playing; p_play is separate (synthetic)"],
                    "data_completeness": SYN, "description": f"{name} ({team}) vs {opp}", "distribution": dist,
                    "event_id": f"{eid}:p{'h' if team == home else 'a'}{k}", "event_start": iso(start), "experiment_id": exp,
                    "factors": {"synthetic": True, "team": team, "opponent": opp}, "generated_at": iso(gen_at), "horizon": "T-6h",
                    "information_cutoff": iso(gen_at - timedelta(seconds=40)), "kind": "player", "lab": LAB[sport],
                    "limitations": [SYN, "experiment unaudited", "Research forecast, not betting advice"],
                    "missing_information": ["everything real"], "model_version": version, "sport": sport,
                })

    def tennis(self, idx, start):
        rng = self.rng
        a, b = rng.choice(len(TENNIS), 2, replace=False)
        pa, pb = TENNIS[a], TENNIS[b]
        p = float(np.clip(rng.beta(4, 4), 0.1, 0.9))
        gen_at = REFERENCE_TIME - timedelta(minutes=50)
        self.forecasts.append({
            "assumptions": ["Hard surface (assumption)", "best of 3; match is completed", "fictional players"],
            "data_completeness": SYN, "description": f"Demo Open Round {idx % 3 + 1}: {pa} vs {pb} (p_home = {pa} wins)",
            "distribution": {"p_deciding_set": r(0.28 + 0.5 * (0.5 - abs(p - 0.5)) * 0.4, 4), "p_home": r(p, 4), "total_games_mean": r(19 + rng.normal(0, 1.5)),
                             "total_games_q05": 13, "total_games_q95": 28, "total_games_sd": r(4.6)},
            "event_id": f"demo-tennis-{idx:03d}", "event_start": iso(start), "experiment_id": "DEMO-E07",
            "factors": {"alternative_p_home": {"elo": r(float(np.clip(p + rng.normal(0, 0.05), 0.05, 0.95)), 4)}, "player_a": pa, "player_b": pb, "synthetic": True},
            "generated_at": iso(gen_at), "horizon": "T-24h", "information_cutoff": iso(gen_at - timedelta(seconds=30)), "kind": "game", "lab": "tennis",
            "limitations": [SYN, "Experiment DEMO-E07 is synthetic and unaudited.", "Not betting advice."], "missing_information": ["everything real"],
            "model_version": "demo-tennis-v2.0", "sport": "tennis",
        })


def build_ledger(g: Gen):
    t0 = REFERENCE_TIME
    idx = {"nba": 0, "ncaam": 0, "nfl": 0}
    plans = [("nba", NBA_TEAMS, 34, 8), ("ncaam", NCAAM_TEAMS, 24, 6), ("nfl", NFL_TEAMS, 6, 4)]
    nba_future = []
    for sport, teams, n_past, n_future in plans:
        for _ in range(n_past):
            start = (t0 - timedelta(days=float(g.rng.uniform(0.3, 6)))).replace(minute=0, second=0, microsecond=0)
            g.game(sport, teams, idx[sport], start, True)
            idx[sport] += 1
        for k in range(n_future):
            start = (t0 + timedelta(hours=float(2 + k * (60 / n_future) + g.rng.uniform(0, 4)))).replace(minute=0, second=0, microsecond=0)
            info = g.game(sport, teams, idx[sport], start, False)
            if sport in ("nba", "nfl") and k < 4:
                g.players(sport, info[0], info[1], info[2], start, t0 - timedelta(minutes=47), f"demo-{sport}-v2.{1 if sport == 'nba' else 0}",
                          "DEMO-E04" if sport == "nba" else "DEMO-E06", PLAYERS)
            if sport == "nba":
                nba_future.append(info)
            idx[sport] += 1
    for k in range(4):
        g.tennis(k, (t0 + timedelta(hours=5 + 7 * k)).replace(minute=0, second=0, microsecond=0))
    g.forecasts.sort(key=lambda f: (f["generated_at"], f["event_id"], f["model_version"], f["horizon"]))
    g.outcomes.sort(key=lambda o: (o["recorded_at"], o["event_id"]))
    return nba_future


def wilson(k, n):
    z = 1.959964
    ph, den = k / n, 1 + z * z / n
    mid = (ph + z * z / (2 * n)) / den
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / den
    return ph, max(0, mid - half), min(1, mid + half)


def crps_gauss(mu, sd, y):
    z = (y - mu) / sd
    return sd * (z * (2 * cdf(z) - 1) + 2 * math.exp(-z * z / 2) / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi))


def cal_bins(pairs, n_bins=10):
    out = []
    for b in range(n_bins):
        m = [x for x in pairs if min(int(x[0] * n_bins), n_bins - 1) == b]
        if not m:
            continue
        f, lo, hi = wilson(sum(y for _, y in m), len(m))
        out.append({"lo": b / n_bins, "hi": (b + 1) / n_bins, "n": len(m), "mean_p": r(np.mean([p for p, _ in m]), 4), "freq": f, "freq_lo": lo, "freq_hi": hi})
    return out


def scored_rows(forecasts, outcomes):
    out = {o["event_id"]: o["outcome"] for o in outcomes}
    rows = []
    for f in forecasts:
        o = out.get(f["event_id"])
        if f["kind"] != "game" or not o or "margin_mean" not in f["distribution"]:
            continue
        rows.append((f, o["home_score"] - o["away_score"], o["home_score"] + o["away_score"]))
    return rows


def prospective(g: Gen, led, outs):
    rows = scored_rows(led, outs)
    groups: dict = {}
    for f, m, t in rows:
        groups.setdefault((f["sport"], f["model_version"], f["horizon"]), []).append((f, m, t))
    summary, scored_games = [], []
    for (sport, mv, hz), xs in sorted(groups.items()):
        pairs = [(f["distribution"]["p_home"], 1 if m > 0 else 0) for f, m, _ in xs]
        ll = float(np.mean([-(math.log(max(1e-9, p)) if y else math.log(max(1e-9, 1 - p))) for p, y in pairs]))
        bins = cal_bins(pairs)
        ece = sum(b["n"] * abs(b["mean_p"] - b["freq"]) for b in bins) / len(pairs)
        summary.append({"sport": sport, "model_version": mv, "horizon": hz, "kind": "game", "target": "win", "n": len(xs), "log_loss": ll,
                        "brier": float(np.mean([(p - y) ** 2 for p, y in pairs])), "accuracy": float(np.mean([(p > .5) == bool(y) for p, y in pairs])),
                        "ece": ece, "calibration": bins})
        for tgt, key, truth in (("margin", "margin", lambda m, t: m), ("total", "total", lambda m, t: t)):
            if key + "_mean" not in xs[0][0]["distribution"]:
                continue
            sdk = "margin_sd" if tgt == "margin" else "total_sd"
            cs = [crps_gauss(f["distribution"][key + "_mean"], f["distribution"][sdk], truth(m, t)) for f, m, t in xs]
            cov = lambda z: float(np.mean([abs(truth(m, t) - f["distribution"][key + "_mean"]) <= z * f["distribution"][sdk] for f, m, t in xs]))
            summary.append({"sport": sport, "model_version": mv, "horizon": hz, "kind": "game", "target": tgt, "n": len(xs), "crps": float(np.mean(cs)),
                            "mae": float(np.mean([abs(truth(m, t) - f["distribution"][key + "_mean"]) for f, m, t in xs])),
                            "coverage50": cov(0.6745), "coverage80": cov(1.2816), "coverage90": cov(1.6449)})
        for f, m, _ in xs:
            scored_games.append({"seq": f["seq"], "sport": sport, "description": f["description"], "event_start": f["event_start"], "generated_at": f["generated_at"],
                                 "horizon": hz, "model_version": mv, "p_home": f["distribution"]["p_home"], "margin": m, "margin_mean": f["distribution"]["margin_mean"]})
    done = {o["event_id"] for o in outs}
    n_pending = sum(1 for f in led if f["event_id"] not in done)
    return {"as_of": iso(REFERENCE_TIME - timedelta(minutes=30)), "n_forecasts": len(led), "n_outcomes": len(outs), "n_pending": n_pending,
            "summary": summary, "scored_games": sorted(scored_games, key=lambda x: x["event_start"])[-60:], "synthetic": True}, groups


def prospective_models(g: Gen, groups):
    rng = np.random.default_rng(SEED + 1)
    models: dict = {}
    for (sport, mv, hz), xs in sorted(groups.items()):
        m = models.setdefault(mv, {"sport": sport, "n_forecast_records": 0, "targets": {}})
        m["n_forecast_records"] += len(xs)
        games = {f["event_id"] for f, _, _ in xs}
        dates = {f["event_start"][:10] for f, _, _ in xs}
        base = {"n_records": len(xs), "n_games": len(games), "n_dates": len(dates), "design_effect_records_per_game": len(xs) / len(games)}

        def boot(vals, by):
            keys = sorted(set(by))
            if len(keys) < 2:
                return None
            arr = np.array(vals); by = np.array(by)
            means = []
            for _ in range(300):
                pick = rng.choice(len(keys), len(keys))
                means.append(float(np.mean(np.concatenate([arr[by == keys[i]] for i in pick]))))
            return [float(np.quantile(means, .025)), float(np.quantile(means, .975))]
        evs = [f["event_id"] for f, _, _ in xs]
        ds = [f["event_start"][:10] for f, _, _ in xs]
        pairs = [(f["distribution"]["p_home"], 1 if mm > 0 else 0) for f, mm, _ in xs]
        losses = [-(math.log(max(1e-9, p)) if y else math.log(max(1e-9, 1 - p))) for p, y in pairs]
        bins = cal_bins(pairs)
        t_win = {**base, "metric": {"name": "log_loss", "value": float(np.mean(losses)), "ci95_game": boot(losses, evs), "ci95_date": boot(losses, ds)},
                 "brier": float(np.mean([(p - y) ** 2 for p, y in pairs])), "accuracy": float(np.mean([(p > .5) == bool(y) for p, y in pairs])),
                 "calibration": {"ece": sum(b["n"] * abs(b["mean_p"] - b["freq"]) for b in bins) / len(pairs), "bins": bins,
                                 "mean_p": float(np.mean([p for p, _ in pairs])), "base_rate": float(np.mean([y for _, y in pairs]))}}
        cs = [crps_gauss(f["distribution"]["margin_mean"], f["distribution"]["margin_sd"], mm) for f, mm, _ in xs]
        zs = [(mm - f["distribution"]["margin_mean"]) / f["distribution"]["margin_sd"] for f, mm, _ in xs]
        pit = [0] * 10
        for z in zs:
            pit[min(9, int(cdf(z) * 10))] += 1
        cov = lambda q: float(np.mean([abs(z) <= q for z in zs]))
        t_mar = {**base, "metric": {"name": "crps", "value": float(np.mean(cs)), "ci95_game": boot(cs, evs), "ci95_date": boot(cs, ds)},
                 "mae": float(np.mean([abs(mm - f["distribution"]["margin_mean"]) for f, mm, _ in xs])),
                 "calibration": {"z_mean": float(np.mean(zs)), "z_sd": float(np.std(zs)), "pit_hist": pit, "coverage50": cov(.6745), "coverage80": cov(1.2816), "coverage90": cov(1.6449)}}
        for tgt, t in (("p_home", t_win), ("margin", t_mar)):
            slot = m["targets"].setdefault(tgt, {"by_horizon": {}})
            slot["by_horizon"][hz] = t
            if "metric" not in slot:
                slot.update({k: v for k, v in t.items()})
    return {"as_of": iso(REFERENCE_TIME - timedelta(minutes=30)), "models": models, "synthetic": True}


EXPERIMENTS = [
    # id, sport, title, status, phase, baseline, primary, delta mean, ci
    ("DEMO-E01", "nba", "Synthetic NBA win probability: ratings and rest", "Replicated", 1, "elo_baseline", "logit_full", -0.0048, 0.0036),
    ("DEMO-E02", "nba", "Synthetic NBA win probability: injury report features", "Inconclusive", 2, "logit_full", "logit_injury", -0.0011, 0.0033),
    ("DEMO-E03", "ncaam", "Synthetic NCAAM win probability: efficiency margin", "Replicated", 1, "elo_baseline", "eff_logit", -0.0062, 0.0030),
    ("DEMO-E04", "nba", "Synthetic NBA player minutes and points distributions", "Preliminary", 2, "last5_median", "boosted_nb", -0.021, 0.015),
    ("DEMO-E05", "nfl", "Synthetic NFL win probability: quarterback adjustment", "Inconclusive", 2, "elo_baseline", "elo_qb", -0.0020, 0.0058),
    ("DEMO-E06", "nfl", "Synthetic NFL player yardage quantiles", "Preliminary", 2, "last4_median", "snap_share_nb", -0.030, 0.034),
    ("DEMO-E07", "tennis", "Synthetic tennis match win probability: surface Elo", "Rejected", 2, "elo_baseline", "surface_elo", 0.0021, 0.0019),
    ("DEMO-E08", "tennis", "Synthetic tennis total games distribution", "Inconclusive", 3, "ss_point", "ss_anchored", -0.004, 0.011),
    ("DEMO-E09", "nba", "Synthetic NBA margin quantiles: heteroscedastic spread", "Validated", 1, "gaussian_const", "gaussian_hetero", -0.047, 0.026),
    ("DEMO-E10", "ncaam", "Synthetic NCAAM totals: pace interaction", "Rejected", 3, "ridge_total", "ridge_pace", 0.0033, 0.0041),
]


def leaderboard(g: Gen):
    rng = np.random.default_rng(SEED + 2)
    rows = []
    for eid, sport, title, status, phase, base, prim, d, hw in EXPERIMENTS:
        audited = status in ("Validated", "Replicated", "Rejected", "Inconclusive") and eid not in ("DEMO-E04", "DEMO-E06")
        n = int(rng.integers(900, 5600))
        lb = float(rng.uniform(0.60, 0.66))
        models = {base: {"n": n, "brier": lb * 0.34, "log_loss": lb, "accuracy": 0.64, "ece": 0.031},
                  prim: {"n": n, "brier": (lb + d) * 0.34, "log_loss": lb + d, "accuracy": 0.65, "ece": 0.020}}
        row = {
            "id": eid, "agent": "synthetic-demo", "sport": sport, "title": title, "task": "binary", "baseline": base, "primary": prim,
            "hypothesis_ids": [f"DEMO-H0{1 + (int(eid[-2:]) % 4)}"], "interpretation": f"{SYN}. Numbers are random draws that illustrate the page, not findings.",
            "weaknesses": "Synthetic: no real data behind this row.", "next_action": "None. Demonstration row.", "status": status, "phase": phase,
            "dataset": {"n_test": n, "note": "synthetic"}, "models": {k: {"description": f"synthetic model {k}", "params": {}, "complexity": 3} for k in models},
            "ablations": None, "scores": {"test": {"loss_metric": "log_loss", "models": models, "vs_baseline": {prim: {"mean": d, "ci95": [d - hw, d + hw]}}}},
            "baseline_test": {"n": n, "log_loss": lb}, "primary_test": {"n": n, "log_loss": lb + d},
            "delta_test": {"mean": d, "ci95": [d - hw, d + hw], "ci95_week": [d - hw * 1.3, d + hw * 1.3], "p": 0.04, "n": n, "n_clusters": n // 6},
        }
        if audited:
            row["audit"] = {"id": eid, "status": status, "replicated": status in ("Replicated", "Validated"), "method": f"{SYN}: no real audit was performed.",
                            "checks": ["Synthetic placeholder check 1", "Synthetic placeholder check 2"], "issues": ["Synthetic data."], "note": "Demonstration audit record.",
                            "audited_at": "2026-12-01"}
        rows.append(row)
    return rows


def write_research(out: Path, board):
    for row in board:
        if row.get("audit"):
            write(out / "research" / "audits" / f"{row['id']}.json", row["audit"])
    hyps = [{"id": f"DEMO-H0{i}", "title": t, "sport": s, "status": st, "finding": f"{SYN}."}
            for i, (t, s, st) in enumerate([("Rest days shift win probability", "nba", "Replicated"), ("Quarterback status shifts margin", "nfl", "Inconclusive"),
                                            ("Surface-specific Elo beats global Elo", "tennis", "Rejected"), ("Pace interaction improves totals", "ncaam", "Rejected")], 1)]
    write(out / "research" / "hypotheses" / "demo.json", hyps)
    (out / "research" / "reports").mkdir(parents=True, exist_ok=True)
    (out / "research" / "reports" / "DEMO_REPORT.md").write_text(
        f"# Demonstration report\n\n**{SYN}.**\n\nThis file exists so the Research Archive has something to render. "
        "It describes no real experiment.\n\n| id | what it shows |\n|---|---|\n| DEMO-E01 | a Replicated row |\n| DEMO-E07 | a Rejected row |\n")
    (out / "research" / "literature").mkdir(parents=True, exist_ok=True)
    (out / "research" / "literature" / "DEMO_NOTES.md").write_text(f"# Demonstration literature note\n\n{SYN}.\n")


def sports_exports(out: Path):
    teams = [{"id": t[:3].upper(), "name": t, "rating": r(float(np.random.default_rng(SEED + i).normal(0, 4)))} for i, t in enumerate(NFL_TEAMS)]
    for k, t in enumerate(teams):
        t["id"] = f"T{k + 1}"
    write(out / "artifacts" / "export" / "sports" / "nfl.json", {
        "sport": "nfl", "title": "Synthetic football lab (demonstration)", "as_of": iso(REFERENCE_TIME - timedelta(hours=1)),
        "datasets": [{"name": "Synthetic schedule", "source": "ops/release/make_demo_data.py", "license": "CC0", "rows": 0, "coverage": "none: fictional", "limitations": ["Not real data"]}],
        "tables": [{"title": "Synthetic test-period scores", "columns": ["experiment", "model", "n", "log_loss"], "rows": [["DEMO-E05", "elo_baseline", 1200, 0.661], ["DEMO-E05", "elo_qb", 1200, 0.659]], "note": SYN}],
        "assumptions": [SYN], "limitations": ["Illustrates the simulator; ratings are random."],
        "simulator": {"kind": "margin", "teams": teams, "home_adv": 2.0, "sigma_margin": 13.2, "total_mean": 45.5, "sigma_total": 13.4,
                      "adjustments": [{"key": "rest_diff", "label": "Rest advantage (home minus away)", "unit": "days", "coef_margin": 0.2, "coef_total": 0, "min": -7, "max": 7, "step": 1, "default": 0, "evidence": "synthetic", "note": "Synthetic coefficient."},
                                      {"key": "wind", "label": "Wind above 8 mph", "unit": "mph", "coef_margin": 0, "coef_total": -0.25, "min": -8, "max": 25, "step": 1, "default": 0, "evidence": "synthetic", "note": "Synthetic coefficient."}],
                      "players": [{"id": f"p{k}", "name": f"{PLAYERS[k]} (QB)", "team": t["id"], "margin_impact": r(float(np.random.default_rng(SEED + 40 + k).uniform(0, 5))), "evidence": "synthetic"} for k, t in enumerate(teams)]},
    })
    write(out / "artifacts" / "export" / "sports" / "nba.json", {
        "sport": "nba", "title": "Synthetic basketball lab (demonstration)", "as_of": iso(REFERENCE_TIME - timedelta(hours=1)),
        "datasets": [], "tables": [], "assumptions": [SYN], "limitations": ["No simulator exported in the demonstration."],
    })
    mf = [{"path": "synthetic/schedule.csv", "source": "ops/release/make_demo_data.py", "license": "CC0", "bytes": 1024, "sha256": hashlib.sha256(b"demo").hexdigest(), "fetched_at": iso(REFERENCE_TIME - timedelta(hours=2))}]
    (out / "data" / "manifests").mkdir(parents=True, exist_ok=True)
    (out / "data" / "manifests" / "nfl.jsonl").write_text("\n".join(dumps(x) for x in mf) + "\n")


def ops_files(out: Path, led):
    t = REFERENCE_TIME
    fin, start = t - timedelta(minutes=35), t - timedelta(minutes=48)
    labs = {k: {"new": n, "refused": 0, "offered": o, "outcomes": 0, "errors": []} for k, n, o in
            [("basketball", 6, 40), ("football", 0, 18), ("intelligence", 0, 0), ("tennis", 4, 8)]}
    PAUSE = "SYNTHETIC DEMO: fictional source paused by policy (no real source is affected)"
    labs["tennis"] = {"new": 0, "refused": 0, "offered": 0, "outcomes": 0, "errors": [], "paused": PAUSE}
    write(out / "artifacts" / "export" / "ops.json", {"started": iso(start), "finished": iso(fin), "ledger_records": len(led), "labs": labs, "synthetic": True})
    plugins = {k: {"last_run_finished": iso(fin), "outcome": "paused" if v.get("paused") else "ok", "paused": v.get("paused"), "new_records": v["new"], "offered": v["offered"], "outcomes_recorded": 0, "errors": []} for k, v in labs.items()}
    refresh = {"basketball: synthetic scoreboard": iso(t - timedelta(minutes=50)), "football: synthetic schedule": iso(t - timedelta(minutes=52)),
               "tennis: synthetic draw": iso(t - timedelta(minutes=55)), "intelligence: synthetic injury feed": iso(t - timedelta(minutes=45))}
    write(out / "artifacts" / "export" / "health.json", {
        "as_of": iso(t - timedelta(minutes=30)),
        "scheduler": {"label": "demo.scheduler", "loaded": True, "plist_exists": True, "state": "synthetic", "runs": 3, "last_exit_code": "0", "slots_local": ["07:00", "11:00", "15:00", "19:00"]},
        "daily_log": {"exists": True, "n_cycles_logged": 3}, "last_cycle": {"started": iso(start), "finished": iso(fin), "ledger_records": len(led), "ok": True},
        "last_successful_cycle": {"started": iso(start), "finished": iso(fin), "ledger_records": len(led)}, "plugins": plugins, "errors": [],
        "last_data_refresh": refresh, "ledger": {"records": len(led), "last_generated_at": max(f["generated_at"] for f in led), "outcomes": 0},
        "next_expected_slot_local": "2026-12-15T11:00:00-05:00", "warnings": ["Source paused by policy: tennis"], "synthetic": True})


def intel(out: Path, nba_future):
    items = []
    for i, (eid, home, away, start, _) in enumerate(nba_future[:5]):
        items.append({"id": f"DEMO-I{i + 1:04d}", "sport": "NBA", "headline": f"{home}: guard listed Questionable (synthetic injury item, {SYN})", "source": "SYNTHETIC DEMO FEED",
                      "url": None, "published_at": iso(REFERENCE_TIME - timedelta(hours=2 + i)), "event_time": iso(start), "retrieved_at": iso(REFERENCE_TIME - timedelta(minutes=45)),
                      "kind": "official", "credibility": "high", "corroboration": "corroborated", "affected_variables": ["win_probability", "margin"], "validated_signal": False,
                      "evidence_note": "synthetic demonstration item", "event": eid})
    write(out / "artifacts" / "export" / "intelligence.json", {
        "as_of": iso(REFERENCE_TIME - timedelta(minutes=45)), "archive": {"snapshots": 0, "note": SYN}, "monid": {"available": False, "note": "Not used in the demonstration."},
        "signal_validation": [{"signal": "synthetic injury items", "status": "no experiment; not a validated signal"}],
        "validated_signal_meaning": "true only after the independent auditor marks the supporting experiment Validated; none of the items here is such a signal", "items": items})


def daily(out: Path, nba_future):
    """Synthetic NBA daily report in the real schema (ops/daily_report.py). Fictional players and teams; labelled throughout."""
    rng = np.random.default_rng(SEED + 7)
    t = REFERENCE_TIME
    items = []
    for k, (eid, home, away, start, _) in enumerate(nba_future[:2]):
        p30 = float(rng.uniform(0.55, 0.9)); p21 = p30 + float(rng.normal(0, 0.02)); pb = p30 + float(rng.normal(0, 0.03))
        ps = [p30, p21, pb]; band = 0.0047
        h = -(p30 * math.log2(p30) + (1 - p30) * math.log2(1 - p30))
        spread = max(ps) - min(ps)
        name = PLAYERS[k]
        mu = float(rng.uniform(22, 32))
        q = lambda m, sd: {"mean": r(m, 1), "q05": r(max(0, m - 1.64 * sd), 1), "q25": r(max(0, m - .67 * sd), 1), "q50": r(m, 1), "q75": r(m + .67 * sd, 1), "q95": r(m + 1.64 * sd, 1)}
        syn_lim = [f"{SYN}", "Not Validated; synthetic example of the report layout"]
        items.append({
            "kind": "player", "event_id": f"{eid}:p{k}", "description": f"{name} ({home}) vs {away} [{SYN}]", "event_start": iso(start),
            "hours_to_tip": r((start - t).total_seconds() / 3600, 2), "expected_outcome": f"Likely to play; median minutes {r(mu, 1)} if he plays (synthetic).",
            "probability": {"target": "plays (participation)", "primary_model": "demo-nba-v3.0-pplay-shadow", "value": r(p30, 4),
                            "interval95_approx": [r(max(0, min(ps) - band), 3), r(min(1, max(ps) + band), 3)], "interval_basis": "synthetic: model spread widened by the audited ECE"},
            "distributions_if_plays": {"min": q(mu, 5), "pts": q(mu * .55, 6), "pra": q(mu * .9, 8)}, "distribution_model": "demo-nba-v2.1", "information_bits": r(h, 4),
            "model_agreement": {"nba-v2.1": r(p21, 4), "nba-v3.0-shadow": r(p30, 4), "benchmark": r(pb, 4), "benchmark_source": "synthetic benchmark",
                                "status": "agree" if spread <= .05 else "mild disagreement", "spread": r(spread, 4)},
            "evidence": {"summary": "SYNTHETIC: DEMO-E04 Replicated; effect -0.013 [-0.014, -0.012] log loss (fictional)."},
            "context": {"injury_status": "Questionable (synthetic)", "report_retrieved_at": iso(start - timedelta(hours=1)), "report_hours_before_tip": 1.0,
                        "teammates_out_new_vacated_minutes": -4.0, "projected_minutes": r(mu, 1), "team_report_submitted": True},
            "freshness": {"report_age_hours_now": r((t - (start - timedelta(hours=1))).total_seconds() / 3600, 2), "model_frame_results_through": iso(t - timedelta(hours=9)),
                          "model_frame_age_hours": 9.0, "forecast_generated_at": iso(t - timedelta(minutes=47)), "forecast_age_hours": 0.78,
                          "data_completeness": f"{SYN}: results through the previous evening; synthetic report."},
            "calibration": {"source": "synthetic audit text (retrospective)", "ece": 0.0047, "ece_phase2": 0.0069, "note": "Not prospective calibration."},
            "prospective": [{"model_version": "demo-nba-v2.1", "target": "p_play", "n_scored": 0, "log_loss": None, "language": "No scored prospective p_play forecasts for demo-nba-v2.1 yet; nothing to judge."},
                            {"model_version": "demo-nba-v3.0-pplay-shadow", "target": "p_play", "n_scored": 12, "log_loss": 0.41, "language": "12 scored prospective p_play records for demo-nba-v3.0-pplay-shadow; too few to judge."}],
            "limitations": syn_lim})
    items.sort(key=lambda x: -x["information_bits"])
    write(out / "artifacts" / "export" / "daily_report.json", {
        "schema_version": 1, "sport": "nba", "synthetic": True, "generated_at": iso(t - timedelta(minutes=40)), "report_date": t.date().isoformat(), "status": "ok", "status_reasons": [SYN],
        "disclaimer": SYN + ". Research only; no odds, no wagering.",
        "selection_rule": {"max_items": 8, "report_within_hours_of_tip": 2.0, "too_few_to_judge_below": 50, "text": [SYN, "Number shown is whatever passes the gates; at most 8.", "Ranked by information content, not by edge."]},
        "data_status": {"ledger_chain_ok": True, "n_nba_forecast_records": 0, "newest_nba_forecast_generated_at": iso(t - timedelta(minutes=47)), "newest_nba_forecast_age_hours": 0.8,
                        "model_frame_results_through": iso(t - timedelta(hours=9)), "model_frame_age_hours": 9.0, "source_paused": None},
        "candidates_considered": 6, "excluded_by_reason": {"synthetic: no injury report within 2 h of tip": 4}, "forecasts": items,
        "limitations": [SYN, "Intervals are approximate."]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "examples" / "demo_data"))
    out = Path(ap.parse_args().out)
    if out.exists():
        shutil.rmtree(out)
    g = Gen()
    nba_future = build_ledger(g)
    led = chain(out / "artifacts" / "ledger" / "forecasts.jsonl", g.forecasts)
    outs = chain(out / "artifacts" / "ledger" / "outcomes.jsonl", g.outcomes)
    pro, groups = prospective(g, led, outs)
    write(out / "artifacts" / "export" / "prospective.json", pro)
    write(out / "artifacts" / "export" / "prospective_models.json", prospective_models(g, groups))
    board = leaderboard(g)
    write(out / "artifacts" / "export" / "leaderboard.json", board)
    write_research(out, board)
    sports_exports(out)
    ops_files(out, led)
    intel(out, nba_future)
    daily(out, nba_future)
    write(out / "DEMO_MANIFEST.json", {
        "synthetic": True, "banner": "SYNTHETIC DEMONSTRATION DATA - not real forecasts", "reference_time": iso(REFERENCE_TIME), "seed": SEED,
        "generator": "ops/release/make_demo_data.py",
        "note": "In demo mode the terminal's clock is frozen at reference_time so the synthetic upcoming events stay upcoming. Every team, player, forecast, outcome and score is fictional."})
    (out / "README.md").write_text(f"# Demo data\n\n**{SYN}.**\n\nGenerated by `ops/release/make_demo_data.py` (seed {SEED}). Run the terminal on it with "
                                    "`cd web && APEX_DEMO=1 npm run dev`.\n")
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"wrote {out} ({size / 1e3:.0f} kB; {len(led)} forecasts, {len(outs)} outcomes)")


if __name__ == "__main__":
    main()
