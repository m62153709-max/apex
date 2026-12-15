"""TEN-E09/E10: are points on serve iid? Match Charting Project point data (CC BY-NC-SA 4.0).

  uv run python -m labs.tennis.iid --stage val    # validation metrics + effect sizes on pre-2024 matches
  uv run python -m labs.tennis.iid --stage test   # once, after the pre-registration
"""
import argparse
import json
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from apex import RAW, ROOT, SEED, experiment, metrics as M
from labs.tennis.common import norm

warnings.filterwarnings("ignore", category=FutureWarning)
MCP = RAW / "tennis" / "mcp"
NORMAL = {"0", "15", "30", "40", "AD"}


def load_points(g: str) -> pd.DataFrame:
    meta = pd.read_csv(MCP / f"charting-{g}-matches.csv", on_bad_lines="skip", encoding_errors="replace")
    meta = meta.drop_duplicates("match_id")
    cols = ["match_id", "Pt", "Gm1", "Gm2", "Pts", "Svr", "PtWinner"]
    d = pd.concat([pd.read_csv(MCP / f"charting-{g}-points-{p}.csv", usecols=cols, low_memory=False,
                               encoding_errors="replace") for p in ("to-2009", "2010s", "2020s")])
    d = d[d.Svr.isin([1, 2]) & d.PtWinner.isin([1, 2])].drop_duplicates(["match_id", "Pt"])
    d = d.merge(meta[["match_id", "Player 1", "Player 2", "Surface"]], on="match_id", how="inner")
    d["date"] = pd.to_datetime(d.match_id.str[:8], format="%Y%m%d", errors="coerce")
    d = d[d.date.notna() & d["Player 1"].notna() & d["Player 2"].notna()]
    d = d.sort_values(["date", "match_id", "Pt"], kind="stable").reset_index(drop=True)
    p1, p2 = d["Player 1"].map(norm), d["Player 2"].map(norm)
    d["server"] = np.where(d.Svr == 1, p1, p2)
    d["returner"] = np.where(d.Svr == 1, p2, p1)
    d["y"] = (d.PtWinner == d.Svr).astype(int)
    s = d.Pts.astype(str).str.split("-", n=1, expand=True)
    d["sp"], d["rp"] = s[0], s[1]
    d["tiebreak"] = ~(d.sp.isin(NORMAL) & d.rp.isin(NORMAL)) | ((d.Gm1 == 6) & (d.Gm2 == 6))
    d["bp"] = (~d.tiebreak) & (((d.rp == "40") & d.sp.isin(["0", "15", "30"])) | ((d.rp == "AD") & (d.sp == "40")))
    d["gp"] = (~d.tiebreak) & (((d.sp == "40") & d.rp.isin(["0", "15", "30"])) | ((d.sp == "AD") & (d.rp == "40")))
    d["season"] = d.date.dt.year
    d["surface"] = d.Surface.fillna("Hard").astype(str).str.split().str[0]
    return d


def add_features(d: pd.DataFrame) -> pd.DataFrame:
    """Every column uses only points played before the current one (priors: strictly earlier dates)."""
    k = 300.0
    base = d.groupby("date").y.agg(["sum", "count"]).cumsum().shift(1)
    mu = ((base["sum"] + 62) / (base["count"] + 100)).fillna(0.62)
    d["mu"] = d.date.map(mu)

    def prior(col, value):
        day = d.assign(v=value).groupby([col, "date"]).v.agg(["sum", "count"])
        before = day.groupby(level=0).cumsum() - day
        idx = pd.MultiIndex.from_frame(d[[col, "date"]])
        return before["sum"].reindex(idx).to_numpy(), before["count"].reindex(idx).to_numpy()

    ws, ns = prior("server", d.y)
    wr, nr = prior("returner", 1 - d.y)
    mu_ = d.mu.to_numpy()
    sdev = (ws - ns * mu_) / (ns + k)
    rdev = (wr - nr * (1 - mu_)) / (nr + k)
    d["prior_p"] = np.clip(mu_ + sdev - rdev, 0.3, 0.9)

    g = d.groupby(["match_id", "server"], sort=False)
    n_before = g.cumcount()
    w_before = g.y.cumsum() - d.y
    inmatch = (w_before + 60 * d.prior_p) / (n_before + 60)

    def logit(p):
        return np.log(p / (1 - p))

    d["x_prior"] = logit(d.prior_p)
    d["x_inmatch"] = logit(inmatch) - logit(d.prior_p)
    prev = g.y.shift(1)
    d["x_prev_serve"] = (2 * prev - 1).fillna(0)
    last4 = sum(g.y.shift(i) for i in (1, 2, 3, 4)) / 4
    d["x_last4"] = (last4 - inmatch).fillna(0)
    m = d.groupby("match_id", sort=False)
    prev_winner, prev_svr = m.PtWinner.shift(1), m.Svr.shift(1)
    d["x_prev_point"] = np.where(prev_winner.isna(), 0, np.where(prev_winner == d.Svr, 1, -1))
    d["x_bp"] = d.bp.astype(float)
    d["x_gp"] = d.gp.astype(float)
    d["x_tb"] = d.tiebreak.astype(float)
    # server was broken in his/her previous service game
    d["game_id"] = ((d.Svr != prev_svr) | (d.Gm1 != m.Gm1.shift(1)) | (d.Gm2 != m.Gm2.shift(1))).cumsum()
    games = d[~d.tiebreak].groupby("game_id").agg(match_id=("match_id", "first"), server=("server", "first"),
                                                  last=("y", "last"))
    games["broken_before"] = (games.groupby(["match_id", "server"])["last"].shift(1) == 0).astype(float)
    d["x_broken"] = d.game_id.map(games.broken_before).fillna(0)
    return d


BASE = ["x_prior", "x_inmatch"]
DYN = ["x_prev_serve", "x_last4", "x_prev_point", "x_bp", "x_gp", "x_tb", "x_broken"]


def momentum_effect(groups, y, n_sim, rng):
    """Observed minus permutation-null mean of P(win|won previous serve point) - P(win|lost it)."""
    same = np.r_[False, groups[1:] == groups[:-1]]
    idx = np.flatnonzero(same)

    def stat(v):
        prev, cur = v[idx - 1], v[idx]
        n1 = prev.sum()
        a = (cur * prev).sum()
        return a / n1 - (cur.sum() - a) / (len(idx) - n1)

    obs = stat(y)
    null = np.array([stat(y[np.lexsort((rng.random(len(y)), groups))]) for _ in range(n_sim)])
    return summarise(obs, null)


def summarise(obs, null):
    eff = obs - null.mean()
    lo, hi = np.percentile(null - null.mean(), [2.5, 97.5])
    return {"observed": float(obs), "null_mean": float(null.mean()), "effect": float(eff),
            "null_ci95": [float(lo), float(hi)],
            "p": float((1 + (np.abs(null - null.mean()) >= abs(eff)).sum()) / (1 + len(null)))}


def shrunk_probs(wins, n):
    """Rescale observed rates so their variance matches the estimated true (noise-free) variance."""
    p = wins / n
    mean = wins.sum() / n.sum()
    total = np.average((p - mean) ** 2, weights=n)
    noise = np.average(mean * (1 - mean) / n, weights=n)
    return mean + (p - mean) * np.sqrt(max(total - noise, 0) / total)


def simulate_games(p, rng):
    """Play one service game per entry of p; returns (bp_points, bp_wins, points, wins)."""
    n = len(p)
    s, r = np.zeros(n, int), np.zeros(n, int)
    alive = np.arange(n)
    bp_n = bp_w = tot_n = tot_w = 0
    while len(alive):
        si, ri = s[alive], r[alive]
        bp = (ri >= 3) & (ri > si)
        win = rng.random(len(alive)) < p[alive]
        bp_n += bp.sum()
        bp_w += (bp & win).sum()
        tot_n += len(alive)
        tot_w += win.sum()
        s[alive] += win
        r[alive] += ~win
        si, ri = s[alive], r[alive]
        alive = alive[~((np.maximum(si, ri) >= 4) & (np.abs(si - ri) >= 2))]
    return bp_n, bp_w, tot_n, tot_w


def breakpoint_effect(d, n_sim, rng):
    """Observed minus iid-game-simulation mean of (win rate at break point - win rate overall)."""
    d = d[~d.tiebreak]
    g = d.groupby(["match_id", "server"], sort=False).agg(w=("y", "sum"), n=("y", "size"),
                                                          games=("game_id", "nunique"))
    g = g[g.games >= 3]
    d = d.set_index(["match_id", "server"]).loc[g.index]
    obs = d.y[d.bp].mean() - d.y.mean()
    p = np.repeat(shrunk_probs(g.w.to_numpy(float), g.n.to_numpy(float)), g.games.to_numpy())
    null = []
    for _ in range(n_sim):
        bn, bw, tn, tw = simulate_games(p, rng)
        null.append(bw / bn - tw / tn)
    return summarise(obs, np.array(null))


def effects(d, n_sim):
    rng = np.random.default_rng(SEED)
    codes = d.groupby(["match_id", "server"], sort=False).ngroup().to_numpy()
    order = np.argsort(codes, kind="stable")
    return {"matches": int(d.match_id.nunique()), "points": int(len(d)),
            "momentum": momentum_effect(codes[order], d.y.to_numpy()[order], n_sim, rng),
            "break_point": breakpoint_effect(d, n_sim, rng)}


def fit(tr, cols):
    X = tr[cols].to_numpy(float)
    return LogisticRegression(C=10.0, max_iter=2000).fit(X, tr.y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["val", "test"], required=True)
    stage = ap.parse_args().stage
    results = {}
    for tour, g, eid in (("atp", "m", "TEN-E09"), ("wta", "w", "TEN-E10")):
        d = add_features(load_points(g))
        frames, coefs = [], {}
        splits = [("val", (2021, 2023))] + ([("test", (2024, 2026))] if stage == "test" else [])
        for split, (lo, hi) in splits:
            tr = d[d.season < lo]
            te = d[(d.season >= lo) & (d.season <= hi)]
            f = pd.DataFrame({"event_id": te.match_id + "#" + te.Pt.astype(str), "event_time": te.date,
                              "season": te.season, "split": split, "y": te.y.astype(float),
                              "group__surface": te.surface, "group__bp": te.bp.astype(int)})
            for name, cols in [("prior", ["x_prior"]), ("iid", BASE), ("dynamic", BASE + DYN)] + \
                              [(f"dynamic_no_{c[2:]}", BASE + [x for x in DYN if x != c]) for c in DYN]:
                m = fit(tr, cols)
                f[f"p__{name}"] = m.predict_proba(te[cols].to_numpy(float))[:, 1]
                if name == "dynamic":
                    coefs[split] = dict(zip(cols, np.round(m.coef_[0], 4).tolist()))
            frames.append(f)
        preds = pd.concat(frames, ignore_index=True)
        if stage == "val":
            print(tour, "points", len(d), "matches", d.match_id.nunique())
            for c in [c for c in preds.columns if c.startswith("p__")]:
                print(f"  {c:28s} ll={M.log_loss(preds.y.to_numpy(), preds[c].to_numpy()):.5f}")
            print("  coef", coefs["val"])
            print("  effects (<2024)", effects(d[d.season < 2024], 200))
            continue
        eff = effects(d[d.season >= 2024], 1000)
        results[tour] = {"test_effects": eff, "dynamic_coefficients": coefs["test"]}
        t = preds[preds.split == "test"]
        b = M.paired_bootstrap(M.log_loss_each(t.y.to_numpy(), t.p__dynamic.to_numpy())
                               - M.log_loss_each(t.y.to_numpy(), t.p__iid.to_numpy()),
                               t.event_time.dt.strftime("%Y-%m-%d").to_numpy())
        status = ("Preliminary" if b["ci95"][1] < 0 and -b["mean"] >= 0.0005 else
                  "Rejected" if b["ci95"][0] > 0 or -b["ci95"][0] < 0.0005 else "Inconclusive")
        txt = (f"Test log-loss difference dynamic minus iid: {b['mean']:+.5f} (95% CI {b['ci95'][0]:+.5f} to "
               f"{b['ci95'][1]:+.5f}). Effects in {eff['matches']} test matches: momentum "
               f"{100 * eff['momentum']['effect']:+.2f} pp (p={eff['momentum']['p']:.3f}); break point "
               f"{100 * eff['break_point']['effect']:+.2f} pp (p={eff['break_point']['p']:.3f}).")
        experiment.save({
            "id": eid, "agent": "tennis", "sport": "tennis",
            "title": f"{tour.upper()} iid-points test (momentum and pressure)",
            "hypothesis_ids": ["TEN-H11", "TEN-H12"], "task": "binary", "baseline": "iid", "primary": "dynamic",
            "dataset": {"sources": ["JeffSackmann/tennis_MatchChartingProject (CC BY-NC-SA 4.0)"],
                        "n_train": int((d.season < 2021).sum()), "n_val": int((preds.split == "val").sum()),
                        "n_test": int((preds.split == "test").sum()), "train_period": "to 2020",
                        "val_period": "2021-2023", "test_period": f"2024-01 to {d.date.max():%Y-%m-%d}"},
            "models": {c[3:]: {"description": "Logistic point model: " + c[3:], "params": {}, "complexity": 3}
                       for c in preds.columns if c.startswith("p__")},
            "ablations": [{"removed": c[2:], "model": f"dynamic_no_{c[2:]}", "note": "leave one indicator out"}
                          for c in DYN],
            "status": status, "interpretation": txt,
            "weaknesses": ["Volunteer-charted matches are not a random sample (stars and late rounds "
                           "over-represented).", "Residual day-form heterogeneity can look like momentum.",
                           "Break-point null depends on a variance correction of match-level serve rates."],
            "next_action": "Replicate on Grand Slam point-by-point; model first and second serve separately.",
            "run_command": "uv run python -m labs.tennis.download && uv run python -m labs.tennis.iid --stage test",
        }, preds)
    if stage == "test":
        (ROOT / "labs" / "tennis" / "results_iid.json").write_text(json.dumps(results, indent=1))
        print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
