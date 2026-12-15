"""Future-perturbation leakage tests on the labs' own feature code.

Every result dated D or later is replaced by random values; features of events dated D or earlier must not change.
Processed outputs are redirected to a temporary directory. `uv run python -m labs.audit.leakage`
"""
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(3)


def same(label, a, b, mask, cols=None):
    cols = cols or [c for c in a.columns if pd.api.types.is_numeric_dtype(a[c])]
    bad = {}
    for c in cols:
        x, y = a.loc[mask, c].to_numpy(float), b.loc[mask, c].to_numpy(float)
        n = int((~np.isclose(x, y, equal_nan=True)).sum())
        if n:
            bad[c] = n
    later = sum(not np.allclose(a.loc[~mask, c].to_numpy(float), b.loc[~mask, c].to_numpy(float), equal_nan=True)
                for c in cols)
    print(f"{label:38s} rows<=D {int(mask.sum()):7d} cols {len(cols):3d} changed: {bad or 'none'} "
          f"(columns changed after D: {later}, should be >0)")


def scramble(df, mask, cols):
    df = df.copy()
    for c in cols:
        v = df.loc[mask, c]
        df.loc[mask, c] = np.where(v.notna(), rng.integers(1, 40, len(v)), v)
    return df


def nfl():
    from labs.football import features as F
    g, (team, qb) = F.load_games(), F.load_pbp_agg()
    D = "2023-11-12"
    m = (g.gameday >= D) & g.result.notna()
    g2 = scramble(g, m, ["home_score", "away_score"])
    g2.loc[m, "result"] = g2.home_score - g2.away_score
    fut = set(g.game_id[m])
    team2 = {k: (rng.normal(), rng.random(), 60.0) if k[0] in fut else v for k, v in team.items()}
    qb2 = {k: [(p, rng.normal() * 9, n) for p, _, n in v] if k in fut else v for k, v in qb.items()}
    cfg = dict(hl=4, carry=0.8, qb_hl=32, qb_k=250, qb_prior=-0.05)
    a = F.design(g, F.team_features(g, (team, qb), **cfg)[0], F.elo_run(g, 20, 25, 0.67)[0])
    b = F.design(g2, F.team_features(g2, (team2, qb2), **cfg)[0], F.elo_run(g2, 20, 25, 0.67)[0])
    cols = [c for k in F.GROUPS for c in F.GROUPS[k]] + ["lg_pts", "s_qb", "s_pf", "s_pa"]
    same("NFL team_features/elo", a, b, g.gameday < D, cols)
    same("NFL team_features/elo (incl. day D)", a, b, g.gameday <= D, cols)


def basketball():
    from labs.basketball import common as C, nba_features as N
    from labs.basketball.exp_ncaam import frame, FULL
    orig = C.load
    D = "2024-01-15"
    for sport in ("nba", "ncaam"):
        base = orig(sport)
        m = (base.date_et >= D) & base.completed
        pert = scramble(base, m, ["home_score", "away_score"] + [c for c in ("h_fg3m", "a_fg3m", "poss") if c in base])
        out = []
        for d in (base, pert):
            C.load = lambda s, d=d: d.copy()
            out.append(C.nba_model_frame() if sport == "nba" else frame())
        C.load = orig
        feats = (C.FULL + C.TOTAL_FEATURES) if sport == "nba" else FULL
        if sport == "nba":
            feats = [f for f in C.RATINGS + ["lg_total", "roll_total", "eff_total", "eff_pace", "lg_eff", "lg_pace"]]
        same(f"BB {sport} ratings/frame", out[0], out[1], out[0].date_et <= D, list(dict.fromkeys(feats)))
    base = N.load_games()
    players = pd.read_parquet(N.OUT / "nba_players.parquet")
    inj = N.injury_reports(base)
    m = (base.date_et >= D) & base.completed
    pert = scramble(base, m, ["home_score", "away_score", "h_fg3m", "a_fg3m", "h_fg3a", "a_fg3a"])
    pp = scramble(players, players.date_et >= D, ["minutes", "points", "field_goals_made"])
    same("BB schedule_features", N.schedule_features(base), N.schedule_features(pert), base.date_et <= D)
    same("BB availability (lag/injury)", N.availability(base, players, inj)[0], N.availability(pert, pp, inj)[0],
         base.date_et <= D, ["inj_delta_h", "inj_delta_a", "lag_delta_h", "lag_delta_a"])


def intelligence():
    from labs.intelligence import nba, nfl as nf, common
    D = pd.Timestamp("2025-01-15")
    g = nba.load_games()
    logs = nba.player_logs
    p = logs()
    a = nba.features(g.copy())[0]
    m = g.order >= D
    g2 = scramble(g, m, ["margin"])
    nba.player_logs = lambda: scramble(p, p.d >= D, ["min", "pts"])
    b = nba.features(g2.copy())[0]
    nba.player_logs = logs
    a["elo"], b["elo"] = common.elo(g, 8, 60, 0.67), common.elo(g2, 8, 60, 0.67)
    same("INT NBA injury features + elo", a, b, g.order <= D,
         ["elo", "d_min_all", "d_min_fresh", "d_pts_fresh", "d_count_out"])
    g = nf.load_games()
    K = pd.Timestamp("2023-11-12", tz="UTC")
    snaps = nf.snap_history
    s = snaps()
    a = nf.features(g.copy())[0]
    fut = set(g.game_id[g.kickoff >= K])
    nf.snap_history = lambda: scramble(s, s.game_id.isin(fut), ["offense_pct", "defense_pct"])
    g2 = scramble(g, g.kickoff >= K, ["margin"])
    b = nf.features(g2.copy())[0]
    nf.snap_history = snaps
    a["elo"], b["elo"] = common.elo(g, 20, 48, 0.67), common.elo(g2, 20, 48, 0.67)
    same("INT NFL injury features + elo", a, b, g.kickoff < K + pd.Timedelta("1D"),
         ["elo", "d_qb", "d_off", "d_def", "d_qb_fresh", "d_off_fresh"])


def baseball():
    from labs.baseball import features as BF, pa, common
    D = pd.Timestamp("2024-07-01")
    gi, pl = common.gameinfo(), BF.pitching_lines()
    fut = set(gi.gid[gi.date >= D])
    g2 = scramble(gi, gi.date >= D, ["hruns", "vruns"])
    g2.loc[(g2.hruns == g2.vruns) & (g2.date >= D), "hruns"] += 1  # never touch past ties
    p2 = scramble(pl, pl.gid.isin(fut), ["p_bfp", "p_r", "p_hr", "p_k", "p_w", "p_ipouts"])
    p2["fipn"] = 13 * p2.p_hr + 3 * (p2.p_w - p2.p_iw + p2.p_hbp) - 2 * p2.p_k
    old = BF.OUT, BF.gameinfo, BF.pitching_lines
    with tempfile.TemporaryDirectory() as tmp:
        BF.OUT = Path(tmp)
        BF.gameinfo, BF.pitching_lines = lambda: gi.copy(), lambda: pl.copy()
        a = BF.build()
        BF.gameinfo, BF.pitching_lines = lambda: g2.copy(), lambda: p2.copy()
        b = BF.build()
    BF.OUT, BF.gameinfo, BF.pitching_lines = old
    a, b = a.set_index("gid"), b.set_index("gid").loc[a.gid]
    b.index = a.index
    cols = [c for c in a.columns if c not in ("hruns", "vruns", "season", "number") and pd.api.types.is_numeric_dtype(a[c])]
    same("MLB game features", a, b, a.date <= D, cols)
    d = pa.load()
    cut = (D - pd.Timestamp("2015-01-01")).days
    d2 = d.copy()
    later = d2.day >= cut
    d2.loc[later, "k"] = rng.integers(0, 2, int(later.sum()))
    d2.loc[later, "bb"] = rng.integers(0, 2, int(later.sum()))
    for label, fn in (("MLB PA as-of rates", lambda x: pa.asof(x, ["batter", "pithand"])[:, 1:]),
                      ("MLB PA league rates", lambda x: pa.league(x, ["pit_bat"]))):
        a, b = pd.DataFrame(fn(d), columns=["k", "bb"]), pd.DataFrame(fn(d2), columns=["k", "bb"])
        same(label, a, b, pd.Series(d.day.to_numpy() <= cut))


if __name__ == "__main__":
    import sys
    for f in ([globals()[n] for n in sys.argv[1:]] or (nfl, intelligence, basketball, baseball)):
        f()
