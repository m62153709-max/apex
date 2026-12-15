"""Shared loaders and the walk-forward decay-ridge margin baseline for Replication A."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from apex import RAW, SEED

OUT_NOTE = "Replication A"


def nba_games(first=2004, last=2026) -> pd.DataFrame:
    """Completed NBA games (regular season type 2 and post season type 3), franchises only."""
    out = []
    for y in range(first, last + 1):
        s = pd.read_parquet(RAW / "nba" / "espn_nba_schedules" / f"nba_schedule_{y}.parquet",
                            columns=["game_id", "date", "game_date", "season_type", "neutral_site", "home_id",
                                     "away_id", "home_score", "away_score", "venue_address_city",
                                     "status_type_completed", "type_abbreviation"])
        s = s[s.status_type_completed.astype(bool)].copy()
        s["season"] = y
        out.append(s)
    g = pd.concat(out, ignore_index=True)
    for c in ("home_id", "away_id", "home_score", "away_score"):
        g[c] = g[c].astype(int)
    g = g[g.home_id.between(1, 30) & g.away_id.between(1, 30) & g.season_type.isin([2, 3])]
    g["day"] = pd.to_datetime(g.game_date.astype(str))
    g["margin"] = g.home_score - g.away_score
    g["neutral"] = g.neutral_site.fillna(False).astype(bool)
    return g.sort_values(["day", "game_id"]).drop_duplicates("game_id").reset_index(drop=True)


def add_rest(g: pd.DataFrame) -> pd.DataFrame:
    """Days off since the previous game of the same season (NaN for season openers), and road-trip length."""
    last, road = {}, {}
    rh, ra, trip = [], [], []
    for r in g.itertuples():
        for side, t, out in (("h", r.home_id, rh), ("a", r.away_id, ra)):
            k = (r.season, t)
            out.append((r.day - last[k]).days - 1 if k in last else np.nan)
            road[k] = 0 if side == "h" else road.get(k, 0) + 1
            if side == "a":
                trip.append(road[k])
            last[k] = r.day
    g["rest_h"], g["rest_a"], g["trip_a"] = rh, ra, trip
    return g


def decay_ridge(g: pd.DataFrame, tau: float, carry: float, lam: float, seasons, home_col="home_court"):
    """Out-of-sample margin forecast for every game in `seasons`, refit per date on strictly earlier games
    of the same season and (down-weighted by `carry`) the previous season."""
    teams = {t: i for i, t in enumerate(sorted(set(g.home_id) | set(g.away_id)))}
    n = len(teams)
    hi, ai = g.home_id.map(teams).to_numpy(), g.away_id.map(teams).to_numpy()
    X = np.zeros((len(g), n + 1))
    X[:, 0] = g[home_col].to_numpy(float)
    X[np.arange(len(g)), hi + 1] = 1
    X[np.arange(len(g)), ai + 1] -= 1
    y = g.margin.to_numpy(float)
    day = g.day.to_numpy().astype("datetime64[D]").astype(int)
    season = g.season.to_numpy()
    pred = np.full(len(g), np.nan)
    pen = np.diag([1e-3] + [lam] * n)
    for s in seasons:
        pool = np.flatnonzero((season == s) | (season == s - 1))
        now = np.flatnonzero(season == s)
        for d in np.unique(day[now]):
            tr = pool[day[pool] < d]
            te = now[day[now] == d]
            if len(tr) < 30:
                pred[te] = 3.0 * X[te, 0]
                continue
            w = np.exp(-(d - day[tr]) / tau) * np.where(season[tr] == s, 1.0, carry)
            Xw = X[tr] * w[:, None]
            b = np.linalg.solve(Xw.T @ X[tr] + pen, Xw.T @ y[tr])
            pred[te] = X[te] @ b
    return pred


GRID = [(tau, c, lam) for tau in (60., 120., 240., 1e6) for c in (0.1, 0.3, 0.6) for lam in (0.5, 2., 6.)]


def tune_decay(g, val_seasons, home_col="home_court", grid=GRID, mask=None):
    val = g.season.isin(val_seasons).to_numpy()
    if mask is not None:
        val = val & mask
    best = None
    for p in grid:
        m = decay_ridge(g, *p, val_seasons, home_col)
        mse = np.mean((g.margin.to_numpy()[val] - m[val]) ** 2)
        if best is None or mse < best[0]:
            best = (mse, p)
    return best[1], best[0]


def second_stage(df: pd.DataFrame, feats: list[str], score_seasons) -> tuple[np.ndarray, np.ndarray]:
    """m0 + OLS(margin - m0 ~ 1 + feats) fitted on all earlier seasons. Returns (mu, sigma) aligned to df."""
    mu = np.full(len(df), np.nan)
    sd = np.full(len(df), np.nan)
    res = (df.margin - df.m0).to_numpy(float)
    X = np.column_stack([np.ones(len(df))] + [df[f].to_numpy(float) for f in feats])
    ok = np.isfinite(res)
    for s in score_seasons:
        tr = ok & (df.season.to_numpy() < s)
        te = df.season.to_numpy() == s
        b = np.linalg.lstsq(X[tr], res[tr], rcond=None)[0]
        mu[te] = df.m0.to_numpy()[te] + X[te] @ b
        sd[te] = np.std(res[tr] - X[tr] @ b)
    return mu, sd


def boot_diff(loss_a, loss_b, groups, n=4000):
    """Paired block bootstrap (blocks = groups) of mean(loss_a - loss_b). Negative favours a."""
    d = pd.DataFrame({"d": np.asarray(loss_a) - np.asarray(loss_b), "g": np.asarray(groups)})
    a = d.groupby("g").d.agg(["sum", "count"]).to_numpy()
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(a), (n, len(a)))
    m = a[idx, 0].sum(1) / a[idx, 1].sum(1)
    return float(d.d.mean()), [float(np.quantile(m, .025)), float(np.quantile(m, .975))]


def base_meta(eid, title, hyps, task, sources, pred, baseline, primary, models, status, interp, weak, nxt, module):
    n = lambda sp: int((pred.split == sp).sum())
    per = lambda sp: f"{int(pred.season[pred.split == sp].min())}-{int(pred.season[pred.split == sp].max())}"
    return {"id": eid, "agent": "replication-a", "phase": 2,
            "sport": {"E01": "nba", "E02": "nba", "E03": "nba", "E04": "nfl", "E05": "nfl", "E06": "nba", "E07": "nba"}[eid[-3:]],
            "title": title, "hypothesis_ids": hyps, "task": task,
            "dataset": {"sources": sources, "n_train": int((pred.season.min() - 1)), "n_val": n("val"), "n_test": n("test"),
                        "train_period": f"seasons before {per('val')}", "val_period": per("val"), "test_period": per("test")},
            "models": models, "baseline": baseline, "primary": primary, "status": status,
            "interpretation": interp, "weaknesses": weak, "next_action": nxt,
            "run_command": f"uv run python -m labs.replication.a.{module}"}
