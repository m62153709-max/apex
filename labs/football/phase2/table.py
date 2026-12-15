"""Pre-game player-game table. Every column except `played` and the y_* columns uses earlier games, this week's injury
report and the schedule only. Unplayed games get the current state (y_* = NaN)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from labs.football import features as F
from labs.football.games import build
from labs.football.phase2 import common as C

HERE = Path(__file__).resolve().parent
SKILL = ["QB", "RB", "FB", "WR", "TE"]
HL = (2, 4, 8)
STATS = ["pass_yds", "pass_att", "rush_yds", "carries", "rec_yds", "rec", "targets", "snaps"]
SHARES = ["snap_pct", "car_share", "tgt_share", "att_share"]
SRC = {"pass_yds": "passing_yards", "pass_att": "attempts", "rush_yds": "rushing_yards", "carries": "carries",
       "rec_yds": "receiving_yards", "rec": "receptions", "targets": "targets"}
SUMS = ["pass_yds", "pass_att", "rush_yds", "carries", "rec_yds", "rec", "targets"]
TEAMV = ["pass_att", "carries", "targets", "snaps", "pass_yds", "rush_yds"]
RATE_DECAY = 0.5 ** (1 / 12)


def load_stats(current=None):
    cols = ["player_id", "game_id", *SRC.values()]
    out = []
    for y in F.YEARS:
        if y < 2012:
            continue
        p = current if (y == 2026 and current is not None) else F.path("stats_player", f"stats_player_week_{y}.parquet")
        out.append(pd.read_parquet(p, columns=cols))
    s = pd.concat(out, ignore_index=True).drop_duplicates(["game_id", "player_id"])
    return s.rename(columns={v: k for k, v in SRC.items()})


class Player:
    def __init__(self):
        self.ew, self.n, self.last, self.team, self.pos, self.date = None, 0, None, None, None, None
        self.dec = {k: 0.0 for k in SUMS}

    def update(self, obs):
        if self.ew is None:
            self.ew = {h: dict(obs) for h in HL}
        else:
            for h in HL:
                a = 1 - 0.5 ** (1 / h)
                e = self.ew[h]
                for k, v in obs.items():
                    e[k] += a * (v - e[k])
        for k in SUMS:
            self.dec[k] = self.dec[k] * RATE_DECAY + obs[k]
        self.n += 1
        self.last = obs


def build_table(start=2012, snaps_file=None, stats_file=None, inj_file=None, until=None):
    """`until`: include unplayed games with kickoff up to this UTC time."""
    cfg = json.loads((HERE.parent / "config.json").read_text())
    g = F.load_games()
    d = build(cfg, g, F.load_pbp_agg())[0]
    d = C.with_kick(d)
    d = d[d.season >= start].sort_values(["kick", "game_id"]).reset_index(drop=True)
    snap = C.snaps(snaps_file)
    stats = load_stats(stats_file)
    inj = C.injuries(d, inj_file)
    names = dict(zip(*[C.players_table()[c] for c in ("gsis_id", "display_name")]))
    positions = dict(zip(*[C.players_table()[c] for c in ("gsis_id", "position")]))
    st = {(r.game_id, r.player_id): tuple(np.nan_to_num([getattr(r, k) for k in SUMS])) for r in stats.itertuples()}
    by_game = {k: v for k, v in snap.groupby(["game_id", "team"])}
    status = {(r.game_id, r.gsis_id): (r.report_status, r.practice_status) for r in inj.itertuples()}
    reported = set(zip(inj.game_id, inj.team))

    P, teams, tvol, allow, lastqb = {}, {}, {}, {}, {}
    base_vol = {"pass_att": 34.0, "carries": 26.0, "targets": 32.0, "snaps": 63.0, "pass_yds": 230.0, "rush_yds": 115.0}
    rows = []
    for x in d.itertuples():
        done = x.result == x.result
        if not done and (until is None or x.kick > until):
            continue
        for tm, opp, qid, sign in ((x.home_team, x.away_team, x.home_qb_id, 1.0),
                                   (x.away_team, x.home_team, x.away_qb_id, -1.0)):
            hist = teams.get(tm, [])[-4:]
            cand = {}
            for game in hist:
                for pid in game:
                    if P.get(pid) is not None and P[pid].team == tm:
                        cand[pid] = P[pid]
            qid = qid if isinstance(qid, str) else lastqb.get(tm)
            added = None
            if isinstance(qid, str) and qid not in cand:
                added = qid
                p = P.get(qid)
                if p is None:
                    p = Player()
                    p.pos = "QB"
                cand[qid] = p
            tv = tvol.get(tm, base_vol)
            al = allow.get(opp, base_vol)
            group = []
            for pid, p in cand.items():
                rs, ps = status.get((x.game_id, pid), (None, None))
                rs = rs if isinstance(rs, str) else ""
                ps = ps if isinstance(ps, str) else ""
                l4 = [gm.get(pid, 0.0) for gm in hist]
                e4 = p.ew[4] if p.ew else {}
                group.append((pid, p, rs, ps, l4, e4))
            out_tgt = sum(e4.get("tgt_share", 0) for *_, rs, ps, l4, e4 in group if rs in ("Out", "Doubtful"))
            out_car = sum(e4.get("car_share", 0) for *_, rs, ps, l4, e4 in group if rs in ("Out", "Doubtful"))
            qb_out = int(any(pid == lastqb.get(tm) and rs in ("Out", "Doubtful") for pid, _, rs, *_ in group))
            now = by_game.get((x.game_id, tm))
            played = {} if now is None else {r.gsis_id: r for r in now.itertuples() if r.offense_snaps > 0}
            for pid, p, rs, ps, l4, e4 in group:
                pos = p.pos or positions.get(pid, "WR")
                above = above_ok = 0
                mine = e4.get("snap_pct", 0)
                for qpid, q, qrs, qps, ql4, qe4 in group:
                    if qpid != pid and (q.pos or "") == pos and qe4.get("snap_pct", 0) > mine:
                        above += 1
                        above_ok += qrs not in ("Out", "Doubtful")
                r = dict(game_id=x.game_id, pid=pid, name=names.get(pid, pid), pos="RB" if pos == "FB" else pos,
                         team=tm, opp=opp, season=x.season, week=x.week, date=x.gameday, kick=x.kick,
                         listed_qb=int(pid == qid), added=int(pid == added), was_qb=int(pid == lastqb.get(tm)),
                         played=float(pid in played) if done else np.nan,
                         st_out=int(rs == "Out"), st_doubt=int(rs == "Doubtful"), st_q=int(rs == "Questionable"),
                         pr_dnp=int(ps.startswith("Did Not")), pr_lim=int(ps.startswith("Limited")),
                         pr_full=int(ps.startswith("Full")), report=int((x.game_id, tm) in reported),
                         frac4=float(np.mean([v > 0 for v in l4])) if l4 else 0.0,
                         pct4=float(np.mean(l4)) if l4 else 0.0, pct_last=l4[-1] if l4 else 0.0,
                         played_last=int(bool(l4) and l4[-1] > 0), n_games=min(p.n, 64),
                         days_off=min((x.kick - p.date).days, 400) if p.date is not None else 400,
                         depth=above, depth_ok=above_ok, vac_tgt=out_tgt, vac_car=out_car, qb_out=qb_out,
                         new_season=int(x.week == 1), margin=sign * x.elo,
                         home=float(sign > 0 and x.location != "Neutral"), dome=x.dome, wind=x.wind, cold=x.cold,
                         team_pts=x.home_pf if sign > 0 else x.away_pf, opp_pts=x.away_pa if sign > 0 else x.home_pa)
                for k in TEAMV:
                    r[f"team_{k}"], r[f"opp_{k}"] = tv[k], al[k]
                for h in HL:
                    for k in STATS + SHARES:
                        r[f"{k}_{h}"] = p.ew[h][k] if p.ew else 0.0
                for k in SUMS:
                    r[f"dec_{k}"] = p.dec[k]
                    r[f"last_{k}"] = p.last[k] if p.last else 0.0
                if done:
                    line = st.get((x.game_id, pid), (0.0,) * len(SUMS))
                    for k, v in zip(SUMS, line):
                        r[f"y_{k}"] = v if pid in played else 0.0
                    r["y_snaps"] = float(played[pid].offense_snaps) if pid in played else 0.0
                rows.append(r)
        if not done:
            continue
        # ---- update state after the game
        for tm, opp, qid in ((x.home_team, x.away_team, x.home_qb_id), (x.away_team, x.home_team, x.away_qb_id)):
            now = by_game.get((x.game_id, tm))
            if now is None:
                continue
            off = now[now.offense_snaps > 0]
            team_snaps = float(off.offense_snaps.max())
            lines = {r.gsis_id: st.get((x.game_id, r.gsis_id), (0.0,) * len(SUMS)) for r in off.itertuples()}
            tot = dict(zip(SUMS, np.sum(list(lines.values()), axis=0)))
            tot["snaps"] = team_snaps
            game = {}
            for r in off.itertuples():
                if r.position not in SKILL:
                    continue
                p = P.get(r.gsis_id)
                if p is None:
                    p = P[r.gsis_id] = Player()
                obs = dict(zip(SUMS, lines[r.gsis_id]))
                obs.update(snaps=float(r.offense_snaps), snap_pct=float(r.offense_pct),
                           car_share=obs["carries"] / max(tot["carries"], 1),
                           tgt_share=obs["targets"] / max(tot["targets"], 1),
                           att_share=obs["pass_att"] / max(tot["pass_att"], 1))
                p.update(obs)
                p.team, p.pos, p.date = tm, r.position, x.kick
                game[r.gsis_id] = float(r.offense_pct)
            teams.setdefault(tm, []).append(game)
            tv = tvol.get(tm, base_vol)
            al = allow.get(opp, base_vol)
            tvol[tm] = {k: tv[k] + 0.15 * (tot[k] - tv[k]) for k in TEAMV}
            allow[opp] = {k: al[k] + 0.12 * (tot[k] - al[k]) for k in TEAMV}
            if isinstance(qid, str):
                lastqb[tm] = qid
    t = pd.DataFrame(rows)
    t["event_id"] = t.game_id + ":p" + t.pid
    for p in ("QB", "RB", "WR", "TE"):
        t[f"is_{p}"] = (t.pos == p).astype(int)
    return t
