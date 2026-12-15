"""NFL-E08 (starting-QB passing yards) and NFL-E09 (receiving yards) distributions vs rolling baselines."""
import json
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from apex import SEED
from labs.football import features as F
from labs.football.games import TEST, VAL, build, compare, emit, m

HERE = Path(__file__).resolve().parent
RUN = "uv run python -m labs.football.players"
SEASONS = VAL + TEST
QB_X = ["roll8", "ewma", "n", "att", "team_py", "team_att", "opp_py", "lg", "margin", "home", "dome", "wind", "cold"]
REC_X = ["roll8", "ewma", "tgt", "share", "air", "ypt", "team_py", "opp_py", "qb_py", "margin", "home", "dome", "wind"]


def load_stats():
    cols = ["player_id", "player_display_name", "position", "season", "game_id", "team", "opponent_team", "attempts",
            "passing_yards", "targets", "receiving_yards", "target_share", "air_yards_share"]
    s = pd.concat([pd.read_parquet(F.path("stats_player", f"stats_player_week_{y}.parquet"), columns=cols)
                   for y in F.YEARS], ignore_index=True)
    for c in ("team", "opponent_team"):
        s[c] = s[c].replace(F.OLD)
    return s


def ew(prev, x, a):
    return x if prev is None else prev + a * (x - prev)


def build_rows(d, stats):
    by_game = {k: v for k, v in stats.groupby("game_id")}
    qb_hist, team, allow, rec = {}, {}, {}, {}
    lg = 230.0
    qrows, rrows = [], []
    for x in d.itertuples():
        s = by_game.get(x.game_id)
        if pd.isna(x.result) or s is None:
            continue
        ctx = dict(dome=x.dome, wind=x.wind, cold=x.cold)
        sides = ((x.home_team, x.away_team, x.home_qb_id, x.home_qb_name, 1.0),
                 (x.away_team, x.home_team, x.away_qb_id, x.away_qb_name, -1.0))
        qb_expect = {}
        for tm, opp, qid, qname, sign in sides:
            h = qb_hist.get(qid)
            py_team, att_team = team.get(tm, (lg, 34.0))
            roll = np.mean([v[0] for v in h]) if h else lg
            qb_expect[tm] = roll
            line = s[s.player_id == qid]
            if line.empty:      # listed starter never appeared (prereg: condition on appearing)
                continue
            qrows.append(dict(
                event_id=f"{x.game_id}_{qid}", event_time=x.gameday, season=x.season, player=qname,
                y=float(line.passing_yards.sum()), roll8=roll, ewma=h.ewm[0] if h else lg,
                att=h.ewm[1] if h else 32.0, n=min(h.starts, 32) / 32 if h else 0.0, team_py=py_team,
                team_att=att_team, opp_py=allow.get(opp, lg), lg=lg, margin=sign * x.elo,
                home=float(sign > 0 and x.location != "Neutral"), **ctx))
        # receivers: eligibility uses prior appearances only
        for r in s[s.position.isin(["WR", "TE", "RB"])].itertuples():
            h = rec.get(r.player_id)
            if h and len(h["last"]) >= 4 and np.mean([v[1] for v in list(h["last"])[-4:]]) >= 4:
                sign = 1.0 if r.team == x.home_team else -1.0
                rrows.append(dict(
                    event_id=f"{x.game_id}_{r.player_id}", event_time=x.gameday, season=x.season,
                    player=r.player_display_name, y=float(r.receiving_yards),
                    roll8=np.mean([v[0] for v in h["last"]]), ewma=h["ry"], tgt=h["tg"], share=h["sh"], air=h["air"],
                    ypt=(h["sy"] + 40 * 7.8) / (h["st"] + 40), team_py=team.get(r.team, (lg, 34))[0],
                    opp_py=allow.get(r.opponent_team, lg), qb_py=qb_expect.get(r.team, lg), margin=sign * x.elo,
                    home=float(sign > 0 and x.location != "Neutral"), **ctx))
        # ---- update state after the game
        for tm, opp, qid, _, _ in sides:
            tl = s[s.team == tm]
            py, att = float(tl.passing_yards.sum()), float(tl.attempts.sum())
            p0, a0 = team.get(tm, (lg, 34.0))
            team[tm] = (p0 + 0.15 * (py - p0), a0 + 0.15 * (att - a0))
            allow[opp] = ew(allow.get(opp, lg), py, 0.12)
            line = s[s.player_id == qid]
            if line.empty:
                continue
            h = qb_hist.get(qid)
            if h is None:
                h = qb_hist[qid] = History()
            h.add(float(line.passing_yards.sum()), float(line.attempts.sum()))
        for r in s[s.position.isin(["WR", "TE", "RB"])].itertuples():
            h = rec.setdefault(r.player_id, {"last": deque(maxlen=8), "ry": None, "tg": None, "sh": None,
                                             "air": None, "sy": 0.0, "st": 0.0})
            tg, ry = float(np.nan_to_num(r.targets)), float(r.receiving_yards)
            h["last"].append((ry, tg))
            for key, v in (("ry", ry), ("tg", tg), ("sh", float(np.nan_to_num(r.target_share))),
                           ("air", float(np.nan_to_num(r.air_yards_share)))):
                h[key] = ew(h[key], v, 0.2)
            h["sy"], h["st"] = 0.95 * h["sy"] + ry, 0.95 * h["st"] + tg
        lg += 0.01 * (np.mean([s[s.team == t].passing_yards.sum() for t in (x.home_team, x.away_team)]) - lg)
    return pd.DataFrame(qrows), pd.DataFrame(rrows)


class History(deque):
    def __init__(self):
        super().__init__(maxlen=8)
        self.ewm, self.starts = None, 0

    def add(self, yards, att):
        self.append((yards, att))
        self.starts += 1
        self.ewm = (yards, att) if self.ewm is None else (ew(self.ewm[0], yards, 0.15), ew(self.ewm[1], att, 0.15))


def walk(d, cols, make):
    out = np.full(len(d), np.nan)
    X = d[cols].to_numpy(float)
    for s in range(2010, 2027):
        tr, te = (d.season < s).to_numpy(), (d.season == s).to_numpy()
        if te.any():
            sc = StandardScaler().fit(X[tr])
            out[te] = make().fit(sc.transform(X[tr]), d.y[tr]).predict(sc.transform(X[te]))
    return out


def sigma(d, mu, hetero):
    """Predictive sd from the same model's residuals on strictly earlier seasons."""
    out = np.full(len(d), np.nan)
    y = d.y.to_numpy(float)
    for s in SEASONS:
        tr = (d.season < s).to_numpy() & np.isfinite(mu)
        te = (d.season == s).to_numpy()
        if hetero:
            b, a = np.polyfit(mu[tr], np.abs(y[tr] - mu[tr]), 1)
            out[te] = np.clip((a + b * mu[te]) * np.sqrt(np.pi / 2), 8, None)
        else:
            out[te] = np.std(y[tr] - mu[tr])
    return out


def run(eid, title, hyps, d, cols, hetero, effect, weak, nxt):
    isval = d.season.isin(VAL).to_numpy()
    y = d.y.to_numpy(float)
    ridge = lambda a: (lambda: Ridge(alpha=a))
    xgbm = lambda depth: (lambda: XGBRegressor(n_estimators=250, max_depth=depth, learning_rate=0.03, subsample=0.8,
                                               min_child_weight=30, n_jobs=2, random_state=SEED))
    # selection on validation only
    upto = d[d.season <= max(VAL)].reset_index(drop=True)
    uv = upto.season.isin(VAL).to_numpy()
    mae = lambda p: float(np.mean(np.abs(upto.y.to_numpy() - p)[uv]))
    alpha = min((mae(walk(upto, cols, ridge(a))), a) for a in [1, 10, 100, 1000])[1]
    depth = min((mae(walk(upto, cols, xgbm(k))), k) for k in [2, 3])[1]
    MU = {"roll8": d.roll8.to_numpy(float), "ewma": d.ewma.to_numpy(float),
          "ridge": walk(d, cols, ridge(alpha)), "gbm": walk(d, cols, xgbm(depth))}
    frame = pd.DataFrame({"event_id": d.event_id, "event_time": d.event_time, "season": d.season,
                          "split": np.where(isval, "val", "test"), "y": y})
    for k, mu in MU.items():
        frame["mu__" + k] = mu
        frame["sigma__" + k] = sigma(d, mu, hetero)
    keep = d.season.isin(SEASONS).to_numpy()
    f = frame[keep].reset_index(drop=True)
    f.attrs["n_train"] = int((d.season <= 2017).sum())
    models = {"roll8": m("mean of the player's last 8 games"), "ewma": m("exponentially weighted mean"),
              "ridge": m("walk-forward ridge", {"alpha": alpha, "features": cols}, "medium"),
              "gbm": m("walk-forward xgboost", {"max_depth": depth, "n_estimators": 250}, "high")}
    g = compare(f, "continuous", "ridge", "gbm")
    t = f[f.split == "test"]
    pit = {lvl: float(np.mean(np.abs(t.y - t.mu__ridge) <= z * t.sigma__ridge))
           for lvl, z in ((50, 0.67449), (80, 1.28155), (95, 1.95996))}
    emit(eid, title, hyps, "continuous", f, "roll8", "ridge", effect, models, weak, nxt, run=RUN,
         extra=(f"gbm minus ridge CRPS {g['mean']:+.4f} [{g['ci95'][0]:+.4f},{g['ci95'][1]:+.4f}]. Ridge Gaussian "
                f"coverage 50/80/95: {pit[50]:.3f}/{pit[80]:.3f}/{pit[95]:.3f}."))


def main():
    g = F.load_games()
    cfg = json.loads((HERE / "config.json").read_text())  # frozen on validation by games.py
    d = build(cfg, g, F.load_pbp_agg())[0]
    qb, rec = build_rows(d, load_stats())
    print("qb rows", len(qb), "zero-yard", int((qb.y == 0).sum()), "receiver rows", len(rec))
    run("NFL-E08", "Starting-QB passing yards distribution", ["NFL-H13"], qb, QB_X, False, -1.0,
        "Population is the schedule file's listed QB conditional on appearing (early injury exits included). Corrected after "
        "the first test run, which wrongly kept 56 listed QBs who never appeared (that run: ridge minus roll8 CRPS "
        "-1.84 [-2.46,-1.22], n=2690). No injury, depth-chart "
        "or forecast-weather inputs. Gaussian constant sd.", "Condition on opponent coverage and pass-rate-over-expected.")
    run("NFL-E09", "Receiving yards distribution (WR/TE/RB with >=4 targets per game recently)", ["NFL-H14"], rec, REC_X,
        True, -0.3,
        "Conditions on the player recording a stat line (players who dressed but had none are absent), which biases "
        "outcomes upward. Gaussian is a poor shape for skewed non-negative yardage.",
        "Fit a zero-inflated gamma or quantile model; add snap counts.")


if __name__ == "__main__":
    main()
