"""Phase III workload data: player-game log with multi-half-life states, team-game volume table, event yardage pmfs.

uv run python -m labs.football.phase3.workload.data
All states are POST-game; rows to predict attach the latest state strictly before kickoff (merge_asof).
"""
import numpy as np
import pandas as pd

from apex import PROCESSED
from labs.football import features as F
from labs.football.phase2 import common as C
from labs.football.phase2.table import SKILL

OUT = PROCESSED / "football_p3" / "workload"
HLS = (1, 1.5, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48)   # games played; Phase II edges were 2 and 8
SHV = ["tgt_share", "car_share", "att_share", "snap_pct", "tgt", "car", "att", "snaps"]
RHL = (8, 24)                                    # rate half-lives (games)
ROFF = (1.0, 0.5)                                # offseason retention of discounted counts
RS = ["rec", "tgt", "rec_yds", "car", "rush_yds", "comp", "att", "pass_yds"]
YMAX = 99


def load_logs():
    cols = ["player_id", "game_id", "team", "season", "week", "attempts", "completions", "passing_yards", "carries",
            "rushing_yards", "targets", "receptions", "receiving_yards"]
    s = pd.concat([pd.read_parquet(F.path("stats_player", f"stats_player_week_{y}.parquet"), columns=cols)
                   for y in range(2012, 2027)], ignore_index=True).drop_duplicates(["game_id", "player_id"])
    s["team"] = s.team.replace(F.OLD).replace(C.TEAM)
    s = s.rename(columns={"attempts": "att", "completions": "comp", "passing_yards": "pass_yds", "carries": "car",
                          "rushing_yards": "rush_yds", "targets": "tgt", "receptions": "rec", "receiving_yards": "rec_yds"})
    s = s.fillna({k: 0 for k in ("att", "comp", "pass_yds", "car", "rush_yds", "tgt", "rec", "rec_yds")})
    tot = s.groupby(["game_id", "team"])[["att", "car", "tgt", "rec", "rec_yds", "rush_yds", "pass_yds", "comp"]].sum()
    tot.columns = ["T_" + c for c in tot.columns]
    return s, tot.reset_index()


def player_log(g, s, tot):
    sn = C.snaps()
    sn = sn[(sn.offense_snaps > 0) & sn.position.isin(SKILL)]
    L = sn.merge(s.drop(columns=["team"]), left_on=["game_id", "gsis_id"], right_on=["game_id", "player_id"], how="left")
    L = L.merge(tot, on=["game_id", "team"], how="left")
    L = L.merge(g[["game_id", "kick", "season", "week"]].rename(columns={"season": "season_g", "week": "week_g"}),
                on="game_id")
    L["season"], L["week"] = L.season_g, L.week_g
    L = L.fillna({k: 0 for k in ("att", "comp", "pass_yds", "car", "rush_yds", "tgt", "rec", "rec_yds")})
    L["snaps"] = L.offense_snaps
    L["snap_pct"] = L.offense_pct
    L["tgt_share"] = L.tgt / L.T_tgt.clip(lower=1)
    L["car_share"] = L.car / L.T_car.clip(lower=1)
    L["att_share"] = L.att / L.T_att.clip(lower=1)
    L = L.rename(columns={"gsis_id": "pid"}).sort_values(["pid", "kick"]).reset_index(drop=True)
    return L.drop(columns=["season_g", "week_g", "player_id", "offense_snaps", "offense_pct", "defense_pct"])


def add_states(L):
    """Exponentially forgotten means (several half-lives) and discounted rate counts with offseason regression."""
    gb = L.groupby("pid", sort=False)
    parts = {}
    for h in HLS:
        e = gb[SHV].ewm(halflife=h, adjust=True).mean().reset_index(level=0, drop=True)
        for v in SHV:
            parts[f"{v}_h{h}"] = e[v].to_numpy(np.float32)
    n = np.zeros(len(L))
    pid = L.pid.to_numpy()
    start = np.r_[True, pid[1:] != pid[:-1]]
    idx = np.arange(len(L)) - np.maximum.accumulate(np.where(start, np.arange(len(L)), 0))
    parts["n_log"] = (idx + 1).astype(np.float32)
    X = L[RS].to_numpy(float)
    seas = L.season.to_numpy()
    for hl in RHL:
        lam = 0.5 ** (1 / hl)
        for off in ROFF:
            D = np.zeros(len(RS))
            out = np.zeros((len(L), len(RS)), np.float32)
            for i in range(len(L)):
                if start[i]:
                    D = np.zeros(len(RS))
                elif seas[i] != seas[i - 1]:
                    D = D * off
                D = D * lam + X[i]
                out[i] = D
            for j, v in enumerate(RS):
                parts[f"d_{v}_{hl}_{off}"] = out[:, j]
    return pd.concat([L, pd.DataFrame(parts)], axis=1)


def attach(t, L):
    """Latest post-game state strictly before kickoff, for every (pid, kick) row of the Phase II table."""
    keep = [c for c in L.columns if c not in ("team", "season", "week", "position", "game_id") + tuple(RS) + ("T_att", "T_car", "T_tgt", "T_rec", "T_rec_yds", "T_rush_yds", "T_pass_yds", "T_comp", "snaps", "snap_pct", "tgt_share", "car_share", "att_share")]
    a = t[["event_id", "pid", "kick"]].sort_values("kick")
    b = L[keep].rename(columns={"kick": "lkick"}).sort_values("lkick")
    m = pd.merge_asof(a, b, left_on="kick", right_on="lkick", by="pid", allow_exact_matches=False)
    return m.drop(columns=["pid", "kick", "lkick"])


def team_games(t, tot):
    """Team-game outcomes and pre-game volume features: EW of own volume and of what the opposing defence allows."""
    base = t.drop_duplicates(["game_id", "team"])[["game_id", "team", "opp", "kick", "season", "week", "margin", "home",
                                                    "dome", "wind", "cold", "team_pts", "opp_pts"]]
    tg = base.merge(tot, on=["game_id", "team"], how="left")
    tg = tg.merge(tot.rename(columns={"team": "opp", **{c: "A" + c[1:] for c in tot.columns if c.startswith("T_")}})
                  [["game_id", "opp", "A_att", "A_car", "A_tgt"]], on=["game_id", "opp"], how="left")
    tg = tg.sort_values(["kick", "game_id", "team"]).reset_index(drop=True)
    vol = {"att": ("T_att", "A_att"), "car": ("T_car", "A_car"), "tgt": ("T_tgt", "A_tgt")}
    new = {}
    for v, (own, alw) in vol.items():
        for h in (2, 4, 8, 16):
            for name, col in ((f"own_{v}_h{h}", own), (f"dal_{v}_h{h}", alw)):
                e = tg.groupby("team")[col].transform(lambda x: x.ewm(halflife=h, ignore_na=True).mean().shift())
                new[name] = e.fillna({"att": 34.0, "car": 26.0, "tgt": 32.0}[v]).to_numpy()
    tg = pd.concat([tg, pd.DataFrame(new)], axis=1)
    # allowance of the defence the team faces: that defence's `dal_*` state in the same game
    d = tg[["game_id", "team"] + [c for c in tg.columns if c.startswith("dal_")]].rename(
        columns={"team": "opp", **{c: c.replace("dal_", "allow_") for c in tg.columns if c.startswith("dal_")}})
    tg = tg.drop(columns=[c for c in tg.columns if c.startswith("dal_")]).merge(d, on=["game_id", "opp"], how="left")
    return tg.drop(columns=["A_att", "A_car", "A_tgt"])


def event_pmfs():
    """Per-season counts of yards per completion (by passer: all), per reception (by receiver position) and per carry
    (by rusher position) from play-by-play. Cumulative pmfs are built walk-forward in the model."""
    pos = C.players_table().set_index("gsis_id").position.to_dict()
    out = []
    for y in range(2012, 2027):
        p = pd.read_parquet(F.path("pbp", f"play_by_play_{y}.parquet"),
                            columns=["season_type", "pass_attempt", "complete_pass", "rush_attempt", "yards_gained",
                                     "receiver_player_id", "rusher_player_id", "sack", "two_point_attempt"])
        p = p[(p.two_point_attempt != 1)]
        c = p[(p.complete_pass == 1) & p.receiver_player_id.notna()]
        out.append(pd.DataFrame({"season": y, "kind": "rec", "pos": c.receiver_player_id.map(pos).fillna("WR"),
                                 "yds": c.yards_gained.clip(-10, YMAX)}))
        r = p[(p.rush_attempt == 1) & p.rusher_player_id.notna()]
        out.append(pd.DataFrame({"season": y, "kind": "car", "pos": r.rusher_player_id.map(pos).fillna("RB"),
                                 "yds": r.yards_gained.clip(-10, YMAX)}))
    E = pd.concat(out)
    E["pos"] = E.pos.replace({"FB": "RB"})
    E.loc[~E.pos.isin(["RB", "WR", "TE", "QB"]), "pos"] = "WR"
    E["yds"] = E.yds.astype(int)
    return E.groupby(["season", "kind", "pos", "yds"]).size().rename("n").reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    g = C.load_games()
    s, tot = load_logs()
    L = add_states(player_log(g, s, tot))
    L.to_parquet(OUT / "log_states.parquet")
    print("log", L.shape, flush=True)
    t = pd.read_parquet(OUT / "table_p2.parquet")
    t = t[~((t.season == 2026) & (t.week == 14))].reset_index(drop=True)
    A = attach(t, L)
    R = t.merge(A.drop_duplicates("event_id"), on="event_id", how="left").drop_duplicates("event_id")
    R = R.reset_index(drop=True)
    R.to_parquet(OUT / "rows.parquet")
    print("rows", R.shape, flush=True)
    tg = team_games(t, tot)
    tg.to_parquet(OUT / "team_games.parquet")
    E = event_pmfs()
    E.to_parquet(OUT / "event_counts.parquet")
    print("team games", tg.shape, "events", len(E))


if __name__ == "__main__":
    main()
