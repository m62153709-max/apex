"""Reconstruct 5-v-5 stints from ESPN-derived play by play (sportsdataverse espn_nba_pbp, CC-BY-4.0, already in
data/raw). Starters from box scores, then substitution events. Output per season: data/processed/basketball_p3/stints_<season>.parquet
and a per-game validation table (reconstructed minutes / plus-minus vs the box score).
No new network traffic except the single dated-cache fetch of the 2027 file (same release, same licence)."""
import sys

import numpy as np
import pandas as pd

from apex import RAW, PROCESSED

OUT = PROCESSED / "basketball_p3"
OUT.mkdir(parents=True, exist_ok=True)
PBP = RAW / "nba" / "espn_nba_pbp"
BOX = RAW / "nba" / "espn_nba_player_boxscores"
COLS = ["game_id", "game_play_number", "period", "clock_minutes", "clock_seconds", "type_text", "team_id", "home_score",
        "away_score", "home_team_id", "away_team_id", "is_substitution", "sub_in_player_id", "sub_out_player_id",
        "is_field_goal", "is_free_throw", "is_offensive_rebound", "is_turnover", "athlete_id_1", "game_date", "season_type"]


def elapsed(period, cm, cs):
    left = cm * 60 + cs
    return np.where(period <= 4, 720.0 * (period - 1) + (720 - left), 2880.0 + 300.0 * (period - 5) + (300 - left))


def one_game(ev, starters):
    """ev sorted events of one game; starters {team_id: [ids]}. Returns (stints list, ok flag, minutes dict, pm dict)."""
    h, a = int(ev.home_team_id.iloc[0]), int(ev.away_team_id.iloc[0])
    if len(starters.get(h, [])) != 5 or len(starters.get(a, [])) != 5:
        return None
    per = ev.period.to_numpy(int)
    t = elapsed(per, ev.clock_minutes.to_numpy(float), ev.clock_seconds.to_numpy(float))
    t = np.maximum.accumulate(t)
    hs, as_ = ev.home_score.to_numpy(float), ev.away_score.to_numpy(float)
    team = ev.team_id.to_numpy(float)
    fga, fta = ev.is_field_goal.to_numpy(bool), ev.is_free_throw.to_numpy(bool)
    orb, tov = ev.is_offensive_rebound.to_numpy(bool), ev.is_turnover.to_numpy(bool)
    sub = ev.is_substitution.to_numpy(bool)
    sin, sout = ev.sub_in_player_id.to_numpy(float), ev.sub_out_player_id.to_numpy(float)
    on = {h: set(starters[h]), a: set(starters[a])}
    n = len(ev)
    # poss contribution per event for the team in team column
    pc = fga * 1.0 + fta * 0.44 - orb * 1.0 + tov * 1.0
    idx = np.flatnonzero(sub)
    # boundaries: sub events and period changes
    pchg = np.flatnonzero(np.diff(per) != 0) + 1          # first event of a new period
    cuts = np.unique(np.concatenate([idx + 1, pchg, [0, n]]))   # segment starts (after the sub event itself)
    cuts = cuts[(cuts >= 0) & (cuts <= n)]
    segs = []
    subset = set(idx.tolist())
    # lineup state before each segment: apply subs located at index cuts[k]-1 when that event is a sub
    lineup_at = {}
    state = {h: set(on[h]), a: set(on[a])}
    bad = 0
    last_applied = -1
    out = []
    prev_score = (0.0, 0.0)
    for k in range(len(cuts) - 1):
        s, e = int(cuts[k]), int(cuts[k + 1])
        if s > 0 and (s - 1) in subset:
            i = s - 1
            tm = int(team[i]) if not np.isnan(team[i]) else None
            if tm in state and not np.isnan(sin[i]) and not np.isnan(sout[i]):
                o, n_in = int(sout[i]), int(sin[i])
                if o in state[tm]:
                    state[tm].discard(o)
                else:
                    bad += 1
                state[tm].add(n_in)
            else:
                bad += 1
        if e <= s:
            continue
        t0 = t[s]
        # time at start: previous event end (or period start)
        t_start = t[s - 1] if (s > 0 and per[s - 1] == per[s]) else (720.0 * (per[s] - 1) if per[s] <= 4 else 2880.0 + 300.0 * (per[s] - 5))
        t_end = t[e - 1]
        if e < n and per[e] == per[e - 1]:
            t_end = t[e - 1]
        dur = max(t_end - t_start, 0.0)
        sc_before = (hs[s - 1], as_[s - 1]) if s > 0 else (0.0, 0.0)
        sc_after = (hs[e - 1], as_[e - 1])
        seg_team = team[s:e]
        ph = float(pc[s:e][seg_team == h].sum())
        pa = float(pc[s:e][seg_team == a].sum())
        out.append((per[s], t_start, dur, tuple(sorted(state[h])), tuple(sorted(state[a])),
                    sc_after[0] - sc_before[0], sc_after[1] - sc_before[1], ph, pa))
    return h, a, out, bad


def build_season(season):
    pbp = pd.read_parquet(PBP / f"play_by_play_{season}.parquet", columns=COLS)
    box = pd.read_parquet(BOX / f"player_box_{season}.parquet",
                          columns=["game_id", "athlete_id", "team_id", "starter", "minutes", "plus_minus", "did_not_play"])
    for c in ("is_field_goal", "is_free_throw", "is_offensive_rebound", "is_turnover", "is_substitution"):
        pbp[c] = pbp[c].fillna(False).astype(bool)
    pbp = pbp[pbp.season_type.isin([2, 3])].sort_values(["game_id", "game_play_number"])
    st = box[box.starter.astype(bool)].groupby(["game_id", "team_id"]).athlete_id.apply(list)
    st_d = {}
    for (gid, tid), v in st.items():
        st_d.setdefault(gid, {})[int(tid)] = [int(x) for x in v]
    rows, vrows = [], []
    bx = box.set_index(["game_id", "athlete_id"])
    for gid, ev in pbp.groupby("game_id", sort=False):
        r = one_game(ev.reset_index(drop=True), st_d.get(gid, {}))
        if r is None:
            vrows.append((gid, 0, np.nan, np.nan, np.nan, 0))
            continue
        h, a, segs, bad = r
        date = ev.game_date.iloc[0]
        mins, pm = {}, {}
        ok5 = True
        for k, (per, t0, dur, hl, al, ph_pts, pa_pts, phs, pas) in enumerate(segs):
            if len(hl) != 5 or len(al) != 5:
                ok5 = False
            rows.append((gid, season, date, k, per, t0, dur, hl, al, ph_pts, pa_pts, phs, pas))
            for p in hl:
                mins[p] = mins.get(p, 0) + dur / 60
                pm[p] = pm.get(p, 0) + ph_pts - pa_pts
            for p in al:
                mins[p] = mins.get(p, 0) + dur / 60
                pm[p] = pm.get(p, 0) + pa_pts - ph_pts
        b = box[box.game_id == gid] if False else None
        vrows.append((gid, int(ok5), bad, 0, 0, len(segs), mins, pm))
    return rows, vrows


def main(seasons):
    for s in seasons:
        rows, vrows = build_season(s)
        df = pd.DataFrame(rows, columns=["game_id", "season", "date", "stint", "period", "t0", "secs", "home", "away",
                                         "pts_h", "pts_a", "poss_h", "poss_a"])
        for side in ("home", "away"):
            arr = np.array([x if len(x) == 5 else (0,) * 5 for x in df[side]], dtype=np.int64)
            for j in range(5):
                df[f"{side[0]}{j + 1}"] = arr[:, j]
            df["ok_" + side] = [len(x) == 5 for x in df[side]]
        df = df.drop(columns=["home", "away"])
        df.to_parquet(OUT / f"stints_{s}.parquet", index=False)
        # validation vs box
        box = pd.read_parquet(BOX / f"player_box_{s}.parquet", columns=["game_id", "athlete_id", "minutes", "plus_minus", "did_not_play"])
        box = box[box.game_id.isin(df.game_id.unique())]
        long = []
        for side, sign in (("h", 1), ("a", -1)):
            cols = [f"{side}{j}" for j in range(1, 6)]
            for c in cols:
                long.append(pd.DataFrame({"game_id": df.game_id, "athlete_id": df[c], "min": df.secs / 60,
                                          "pm": sign * (df.pts_h - df.pts_a)}))
        long = pd.concat(long).groupby(["game_id", "athlete_id"]).sum().reset_index()
        m = box.merge(long, on=["game_id", "athlete_id"], how="outer")
        m["minutes"] = m.minutes.fillna(0); m["min"] = m["min"].fillna(0)
        m["plus_minus"] = pd.to_numeric(m.plus_minus, errors="coerce")
        g = m.groupby("game_id").apply(lambda x: pd.Series({
            "max_min_err": (x.minutes - x["min"]).abs().max(), "mean_min_err": (x.minutes - x["min"]).abs().mean(),
            "pm_err": (x.plus_minus - x.pm).abs().mean(), "n_pm": x.plus_minus.notna().sum()}), include_groups=False)
        g.reset_index().to_parquet(OUT / f"validation_{s}.parquet", index=False)
        print(s, "games", df.game_id.nunique(), "stints", len(df), "bad5", int((~(df.ok_home & df.ok_away)).sum()),
              "median mean_min_err", round(g.mean_min_err.median(), 3), "share games max_min_err<=2:", round((g.max_min_err <= 2).mean(), 3),
              "pm_err med", round(g.pm_err.median(), 3), flush=True)


if __name__ == "__main__":
    main([int(x) for x in sys.argv[1:]] or [2024])
