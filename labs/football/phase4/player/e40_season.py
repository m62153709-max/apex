"""NFL-E40 (Phase III gap): team season-win distributions from game-level probabilities (Poisson-binomial, independent games) and their calibration, test 2022-2026.
Not a full season Monte Carlo (no rating uncertainty propagation); this is the cheap, honest calibration check.
uv run python -m labs.football.phase4.player.e40_season"""
import json
import warnings

import numpy as np
import pandas as pd

from apex import RAW, experiment, metrics as Mx
from labs.football.phase3.team import evalcore as EV
from labs.football.phase4.player import common4 as C

warnings.filterwarnings("ignore")
OLD = {"OAK": "LV", "SD": "LAC", "STL": "LA", "SL": "LA"}


def pb(ps):
    d = np.zeros(len(ps) + 1); d[0] = 1.0
    for p in ps:
        d[1:] = d[1:] * (1 - p) + d[:-1] * p
        d[0] *= (1 - p)
    return d


def main():
    g = pd.read_csv(RAW / "nfl" / "games.csv")[["game_id", "season", "home_team", "away_team", "home_score", "away_score", "game_type"]]
    for c in ("home_team", "away_team"):
        g[c] = g[c].replace(OLD)
    g = g.set_index("game_id")
    src = {}
    m, p = experiment.load("NFL-E36"); p = p[p.split == "test"].set_index("event_id")
    off = EV.MOFF
    pg = np.stack(p.pmf__ssm_gauss.to_numpy()); pk = np.stack(p.pmf__ssm_key.to_numpy())
    src["ssm_gauss"] = pd.Series(pg[:, off + 1:].sum(1) + 0.5 * pg[:, off], index=p.index)
    src["ssm_key"] = pd.Series(pk[:, off + 1:].sum(1) + 0.5 * pk[:, off], index=p.index)
    _, e04 = experiment.load("NFL-E04"); e04 = e04[e04.split == "test"].set_index("event_id")
    src["elo_qb"] = e04.p__elo_qb
    _, e02 = experiment.load("NFL-E02"); e02 = e02[e02.split == "test"].set_index("event_id")
    src["logit_full"] = e02.p__logit_full
    gi = g.loc[p.index]
    rows = []
    for (s, t), _ in [((s, t), 0) for s in sorted(gi.season.unique()) for t in sorted(set(gi.home_team) | set(gi.away_team))]:
        gs = gi[(gi.season == s) & ((gi.home_team == t) | (gi.away_team == t)) & (gi.game_type == "REG")]
        if len(gs) < 8:
            continue
        home = (gs.home_team == t).to_numpy()
        hs, as_ = gs.home_score.to_numpy(float), gs.away_score.to_numpy(float)
        wins = np.where(home, hs > as_, as_ > hs).sum() + 0.5 * (hs == as_).sum()
        r = {"season": s, "team": t, "n": len(gs), "wins": wins}
        for k, ser in src.items():
            ph = ser.reindex(gs.index).to_numpy(float)
            if np.isnan(ph).any():
                r[k] = None
                continue
            pt = np.where(home, ph, 1 - ph)
            r["pmf_" + k] = pb(pt)
        r["pmf_const"] = pb(np.full(len(gs), 0.5))
        rows.append(r)
    D = pd.DataFrame(rows)
    allok = np.all([D["pmf_" + k].notna() for k in src], axis=0)
    D = D[allok].reset_index(drop=True)
    D["wy"] = np.floor(D.wins).astype(int)
    out = {}
    for k in list(src) + ["const"]:
        if "pmf_" + k not in D:
            continue
        pm = D["pmf_" + k]
        ok = pm.notna()
        ls = np.array([-np.log(max(x[w], 1e-6)) for x, w in zip(pm[ok], D.wy[ok])])
        cdf = [np.cumsum(x) for x in pm[ok]]
        u = np.array([(c[w - 1] if w > 0 else 0.0) + 0.5 * (x[w]) for c, x, w in zip(cdf, pm[ok], D.wy[ok])])
        cov = {}
        for lvl in (0.5, 0.8, 0.9):
            lo, hi = (1 - lvl) / 2, 1 - (1 - lvl) / 2
            cov[str(lvl)] = float(np.mean([(np.searchsorted(c, lo) <= w) and (w <= np.searchsorted(c, hi)) for c, w in zip(cdf, D.wy[ok])]))
        sd_pred = np.array([np.sqrt(((np.arange(len(x)) - (x * np.arange(len(x))).sum()) ** 2 * x).sum()) for x in pm[ok]])
        z = (D.wins[ok].to_numpy() - np.array([(x * np.arange(len(x))).sum() for x in pm[ok]])) / sd_pred
        out[k] = {"ls": ls, "u": u, "cov": cov, "z_sd": float(z.std()), "idx": np.flatnonzero(ok.to_numpy())}
    cl = D.season.astype(str).to_numpy()
    res = {"n_team_seasons": int(len(D)), "per": {}}
    base = out["const"]["ls"]
    for k, v in out.items():
        r = {"ls": float(v["ls"].mean()), "cov": v["cov"], "z_sd": v["z_sd"], "pit_mean": float(v["u"].mean())}
        if k != "const":
            b = Mx.paired_bootstrap(v["ls"] - base, np.array([f"{a}_{b}" for a, b in zip(D.season, D.team)]))
            r["vs_const"] = {"mean": float(b["mean"]), "ci95": [float(x) for x in b["ci95"]]}
        res["per"][k] = r
    # tabulate
    (C.OUT / "e40_results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    ok = D.pmf_ssm_gauss.notna()
    d = D[ok].reset_index(drop=True)
    K = 18
    pad = lambda x: np.r_[x, np.zeros(K - len(x))]
    f = pd.DataFrame({"event_id": d.season.astype(str) + "_" + d.team, "event_time": pd.to_datetime(d.season.astype(str) + "-12-31"), "season": d.season.astype(int), "split": "test", "y": d.wy.astype(float)})
    names = {"ssm_gauss": "ssm_gauss", "elo_qb": "elo_qb", "logit_full": "logit_full", "const": "const"}
    for k in names:
        f["pmf__" + k] = [pad(x) / pad(x).sum() for x in d["pmf_" + k]]
    r = res["per"]
    txt = (f"Season win totals as Poisson-binomial over each team's regular-season games using game win probabilities (ties count half a win, floored), test 2022-2026 ({len(f)} team-seasons; 2026 is partial: games played so far). "
           "Log score of actual wins (lower better): " + ", ".join(f"{k} {v['ls']:.4f}" for k, v in r.items()) + ". "
           + "; ".join(f"{k} minus constant 0.5 {v['vs_const']['mean']:+.4f} [{v['vs_const']['ci95'][0]:+.4f},{v['vs_const']['ci95'][1]:+.4f}]" for k, v in r.items() if "vs_const" in v)
           + ". Central interval coverage 50/80/90%: " + "; ".join(f"{k} {v['cov']['0.5']:.2f}/{v['cov']['0.8']:.2f}/{v['cov']['0.9']:.2f}" for k, v in r.items())
           + ". Sd of standardised error (1.0 if calibrated): " + ", ".join(f"{k} {v['z_sd']:.2f}" for k, v in r.items())
           + ". Independent-games Poisson-binomial ignores rating uncertainty and injuries within the season, so intervals are expected to be too narrow where z sd > 1.")
    meta = {"id": "NFL-E40", "agent": "football", "sport": "nfl", "phase": 4, "title": "Team season-win distributions from game probabilities: calibration (E40 gap, cheap version)", "hypothesis_ids": ["NFL-H44"],
            "task": "count", "dataset": {"sources": ["nflverse schedules", "NFL-E36 saved pmfs", "NFL-E02", "NFL-E04"], "n_train": 0, "n_val": 0, "n_test": len(f), "train_period": "frozen Phase III/I models",
                                         "val_period": "none", "test_period": "2022-2026 (previously examined seasons, L0)"},
            "models": {k: {"description": k, "params": {}, "complexity": "low"} for k in names}, "baseline": "const", "primary": "ssm_gauss", "status": "Inconclusive", "interpretation": txt,
            "weaknesses": "Not a full Monte Carlo of the season; independence of games; 128 complete team-seasons plus partial 2026; oracle starting QB inside ssm; market probabilities deliberately not used.",
            "next_action": "A real season MC needs the filter's posterior over ratings; not done.", "run_command": "uv run python -m labs.football.phase4.player.e40_season", "n_variants_tried": 4,
            "selection_data": "none (frozen models)", "minimum_effect": "none registered (descriptive calibration check)"}
    experiment.save(meta, f)


if __name__ == "__main__":
    main()
