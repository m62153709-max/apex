"""As-of-date game features. Everything for a game uses only games on earlier dates."""
import json
from collections import defaultdict
import numpy as np
import pandas as pd
from labs.baseball.common import FRANCHISE, OUT, gameinfo, retro, YEARS

HALF_PITCH = 365.0   # days, pitcher skill decay
HALF_TEAM = 120.0    # days, team run-rate decay


def pitching_lines():
    cols = ["gid", "id", "team", "p_ipouts", "p_bfp", "p_hr", "p_r", "p_w", "p_iw", "p_k", "p_hbp", "p_gs",
            "gametype", "stattype"]
    p = pd.concat([retro(y, "pitching", cols) for y in YEARS], ignore_index=True)
    p = p[(p.gametype == "regular") & (p.stattype == "value")].copy()
    p["team"] = p.team.replace(FRANCHISE)
    num = ["p_ipouts", "p_bfp", "p_hr", "p_r", "p_w", "p_iw", "p_k", "p_hbp", "p_gs"]
    p[num] = p[num].apply(pd.to_numeric, errors="coerce").fillna(0)
    p["fipn"] = 13 * p.p_hr + 3 * (p.p_w - p.p_iw + p.p_hbp) - 2 * p.p_k  # FIP numerator
    return p


class Decay:
    """Exponentially decayed sums, decayed to the query date."""
    def __init__(self, k, half):
        self.s, self.t, self.half = np.zeros(k), None, half

    def at(self, day):
        return self.s if self.t is None else self.s * 0.5 ** ((day - self.t) / self.half)

    def add(self, day, v):
        self.s, self.t = self.at(day) + v, day


def snapshot(g, lines, day, league, team_runs, pit, bpen, park_factor):
    """End-of-2026 states (same formulas as the features), used by the dashboard export."""
    lg = league.at(day)
    lg_rpg, lg_ra = lg[0] / lg[1], lg[4] / lg[2]
    last = g[g.season == g.season.max()]
    teams = {}
    for t in sorted(set(last.hometeam)):
        tr, b = team_runs[t].at(day), bpen[t].at(day)
        teams[t] = {"off": (tr[0] + 30 * lg_rpg) / (tr[2] + 30) / lg_rpg,
                    "def": (tr[1] + 30 * lg_rpg) / (tr[2] + 30) / lg_rpg,
                    "bp": (b[2] + 600 * lg_ra) / (b[0] + 600) / lg_ra}
    n_starts, sp_team = defaultdict(int), {}
    for gid in last.gid:
        for q in lines[gid][lines[gid].p_gs == 1].itertuples():
            n_starts[q.id] += 1
            sp_team[q.id] = q.team
    starters = {}
    for pid, n in n_starts.items():
        v = pit[pid].at(day)
        starters[pid] = {"team": sp_team[pid], "starts_2026": n,
                         "sp": (v[2] + 250.0 * lg_ra * 1.03) / (v[0] + 250.0) / lg_ra}
    sites = last.groupby("site").hometeam.agg(["size", "first"])
    pf = {s: {"factor": park_factor(s, int(g.season.max()) + 1), "home": r["first"]}
          for s, r in sites[sites["size"] >= 40].iterrows()}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"lg_rpg": lg_rpg, "teams": teams, "starters": starters, "parks": pf,
               "last_date": str(g.date.max().date())}, open(OUT / "snapshot.json", "w"))


def build():
    g = gameinfo()
    p = pitching_lines()
    g = g[g.suspend.isna() & (g.vruns != g.hruns)].reset_index(drop=True)
    lines = {gid: d for gid, d in p.groupby("gid", sort=False)}
    g = g[g.gid.isin(lines)].reset_index(drop=True)

    team_runs = defaultdict(lambda: Decay(3, HALF_TEAM))    # rs, ra, games
    pit = defaultdict(lambda: Decay(5, HALF_PITCH))         # bf, fipn, r, outs, apps
    starts = defaultdict(lambda: Decay(2, HALF_PITCH))      # bf, starts
    bpen = defaultdict(lambda: Decay(3, HALF_TEAM))         # bf, fipn, r
    league = Decay(5, 365.0)                                # runs(team-games), team-games, bf, fipn, r
    park_hist = defaultdict(lambda: [0.0, 0])               # (site, season) -> runs, games
    road_hist = defaultdict(lambda: [0.0, 0])               # (team, season) -> runs in road games, games
    home_at = defaultdict(set)                              # (site, season) -> home teams
    season_rec = defaultdict(lambda: np.zeros(4))           # (team, season) -> w, g, rs, ra
    last_game, last_start, pen_log = {}, {}, defaultdict(list)
    rows = []

    def park_factor(site, season):
        num = den = n = 0.0
        for s in (season - 1, season - 2, season - 3):
            r, k = park_hist.get((site, s), (0.0, 0))
            if not k:
                continue
            road = [road_hist.get((t, s), (0.0, 0)) for t in home_at[(site, s)]]
            rr, rk = sum(x[0] for x in road), sum(x[1] for x in road)
            if rk:
                num += r; den += k * rr / rk; n += k
        if den == 0:
            return 1.0
        w = n / (n + 100.0)
        return 1.0 + w * (num / den - 1.0)

    day0 = pd.Timestamp("2015-01-01")
    for date, games in g.groupby("date", sort=True):
        day = (date - day0).days
        lg = league.at(day)
        lg_rpg = lg[0] / lg[1] if lg[1] > 100 else 4.4
        lg_fip = lg[3] / lg[2] if lg[2] > 1000 else 0.0
        lg_ra = lg[4] / lg[2] if lg[2] > 1000 else 0.115
        for r in games.itertuples():
            d = lines[r.gid]
            row = {"gid": r.gid, "date": date, "season": r.season, "number": r.number, "home": r.hometeam,
                   "away": r.visteam, "site": r.site, "hruns": r.hruns, "vruns": r.vruns,
                   "temp": r.temp, "wind_out": r.wind_out, "lg_rpg": lg_rpg,
                   "park": park_factor(r.site, r.season)}
            for side, t in (("h", r.hometeam), ("a", r.visteam)):
                dt = d[d.team == t]
                sp = dt[dt.p_gs == 1]
                sp_id = sp.id.iloc[0] if len(sp) else None
                row[f"{side}_sp"] = sp_id
                tr = team_runs[t].at(day)
                row[f"{side}_off"] = (tr[0] + 30 * lg_rpg) / (tr[2] + 30) / lg_rpg
                row[f"{side}_def"] = (tr[1] + 30 * lg_rpg) / (tr[2] + 30) / lg_rpg
                v = pit[sp_id].at(day) if sp_id else np.zeros(5)
                prior = 250.0
                row[f"{side}_sp_fip"] = (v[1] + prior * (lg_fip + 0.02)) / (v[0] + prior) - lg_fip
                row[f"{side}_sp_ra"] = (v[2] + prior * lg_ra * 1.03) / (v[0] + prior) / lg_ra
                row[f"{side}_sp_bf"] = v[0]
                s = starts[sp_id].at(day) if sp_id else np.zeros(2)
                row[f"{side}_sp_depth"] = (s[0] + 3 * 21.0) / (s[1] + 3)
                row[f"{side}_sp_rest"] = min(day - last_start[sp_id], 10) if sp_id in last_start else 10
                b = bpen[t].at(day)
                row[f"{side}_bp_fip"] = (b[1] + 600 * lg_fip) / (b[0] + 600) - lg_fip
                row[f"{side}_bp_ra"] = (b[2] + 600 * lg_ra) / (b[0] + 600) / lg_ra
                recent = pen_log[t]
                row[f"{side}_bp_load1"] = sum(bf for dd, bf in recent if day - dd <= 1)
                row[f"{side}_bp_load3"] = sum(bf for dd, bf in recent if day - dd <= 3)
                row[f"{side}_rest"] = min(day - last_game[t], 5) if t in last_game else 5
                cur, prev = season_rec[(t, r.season)], season_rec[(t, r.season - 1)]
                row[f"{side}_wp_std"] = (cur[0] + 10) / (cur[1] + 20)
                row[f"{side}_rd_std"] = (cur[2] - cur[3]) / (cur[1] + 20)
                row[f"{side}_wp_prev"] = prev[0] / prev[1] if prev[1] else 0.5
                row[f"{side}_games"] = cur[1]
            rows.append(row)
        # update state only after all games of the date have been featurised
        for r in games.itertuples():
            d = lines[r.gid]
            for t, rs, ra in ((r.hometeam, r.hruns, r.vruns), (r.visteam, r.vruns, r.hruns)):
                team_runs[t].add(day, np.array([rs, ra, 1.0]))
                rec = season_rec[(t, r.season)]
                rec += np.array([rs > ra, 1.0, rs, ra])
                last_game[t] = day
                league.add(day, np.array([rs, 1.0, 0, 0, 0]))
                for q in d[d.team == t].itertuples():
                    pit[q.id].add(day, np.array([q.p_bfp, q.fipn, q.p_r, q.p_ipouts, 1.0]))
                    league.add(day, np.array([0, 0, q.p_bfp, q.fipn, q.p_r]))
                    if q.p_gs == 1:
                        starts[q.id].add(day, np.array([q.p_bfp, 1.0]))
                        last_start[q.id] = day
                    else:
                        bpen[t].add(day, np.array([q.p_bfp, q.fipn, q.p_r]))
                        pen_log[t].append((day, q.p_bfp))
                pen_log[t] = [(dd, bf) for dd, bf in pen_log[t] if day - dd <= 4]
            total = r.hruns + r.vruns
            ph = park_hist[(r.site, r.season)]; ph[0] += total; ph[1] += 1
            home_at[(r.site, r.season)].add(r.hometeam)
            rd = road_hist[(r.visteam, r.season)]; rd[0] += total; rd[1] += 1
    snapshot(g, lines, (g.date.max() - day0).days + 1, league, team_runs, pit, bpen, park_factor)
    f = pd.DataFrame(rows)
    f["temp"] = f.temp.fillna(70.0)
    OUT.mkdir(parents=True, exist_ok=True)
    f.to_parquet(OUT / "game_features.parquet", index=False)
    return f


if __name__ == "__main__":
    f = build()
    print(f.shape, f.season.value_counts().sort_index().to_dict())
    print(f.describe().T.to_string())
