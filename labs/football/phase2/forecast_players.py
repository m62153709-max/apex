"""Prospective player records and outcomes for labs/football/prospective.py.

Models are fit on seasons < 2026, as in the tested walk-forward procedure (players.py), and cached under
data/processed/football/. Stat distributions are conditional on playing; p_play is separate.
"""
import json
import pickle
from datetime import timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from apex import ROOT
from labs.football import features as F
from labs.football.phase2 import players as PL
from labs.football.phase2.table import SRC, build_table

VERSION = "nfl-v2.0"
ET = ZoneInfo("America/New_York")
PER_DAY = 200
STAT_EXP = {s: v[0] for s, v in PL.SPEC.items()}
AUDITS = ROOT / "research" / "audits"
# physical bounds for quantiles (conditional on playing): counts cannot be negative; yardage bounds are beyond the
# extremes seen in single games, so a long left tail is not cut
BOUNDS = {"pass_att": (0, 80), "carries": (0, 50), "targets": (0, 30), "rec": (0, 25), "snaps": (0, 100),
          "pass_yds": (-20, 700), "rush_yds": (-30, 400), "rec_yds": (-30, 400)}
FINAL_REPORT_HOURS = 72     # the p(play) model with report features was trained on final (Friday) reports


def audit_status(eid):
    """Verdict from research/audits/<id>.json; never the author's own metadata status."""
    try:
        return json.loads((AUDITS / f"{eid}.json").read_text())["status"]
    except (OSError, KeyError, ValueError):
        return "no audit record"


def clip_quantiles(stat, q):
    """Clip to the stat's physical range, then keep the quantiles non-decreasing."""
    lo, hi = BOUNDS[stat]
    return np.maximum.accumulate(np.clip(np.asarray(q, float), lo, hi), axis=-1)


def use_report_model(has_report, hours_to_kickoff):
    """Report-feature model only for (near-)final reports; mid-week partial reports get the no-report model."""
    return bool(has_report) and hours_to_kickoff <= FINAL_REPORT_HOURS


def games_without_stats(d, snaps_file, stats_file):
    """Completed current-season games missing snap counts or stat lines (stale roles for both teams)."""
    done = d[(d.season == 2026) & d.result.notna()]
    snap = set(pd.read_parquet(snaps_file, columns=["game_id"]).game_id)
    stat = set(pd.read_parquet(stats_file, columns=["game_id"]).game_id)
    return {x.game_id: (x.home_team, x.away_team) for x in done.itertuples()
            if x.game_id not in snap or x.game_id not in stat}


def qb_carry_forward(d, upcoming_ids):
    """How many teams' schedule-listed QB equals the QB listed for their previous completed game."""
    last = {}
    for x in d[d.result.notna()].itertuples():
        last[x.home_team], last[x.away_team] = x.home_qb_id, x.away_qb_id
    same = n = 0
    for x in d[d.game_id.isin(upcoming_ids)].itertuples():
        for tm, q in ((x.home_team, x.home_qb_id), (x.away_team, x.away_qb_id)):
            if isinstance(q, str) and isinstance(last.get(tm), str):
                n += 1
                same += q == last[tm]
    return same, n


def qb_note(d, upcoming_ids):
    same, n = qb_carry_forward(d, upcoming_ids)
    return (f"starting QB is the nflverse schedule field, which looks carried forward rather than announced: {same} of "
            f"{n} teams list the same QB as their previous game (historic change rate 11.3%); QB-dependent forecasts "
            f"(passing, QB roles) are carry-forward, not confirmed starters")


def current_files(refreshed):
    return {"snaps_file": refreshed("snap_counts", "snap_counts_new_2026.parquet"),
            "stats_file": refreshed("stats_player", "stats_player_week_2026.parquet"),
            "inj_file": refreshed("injuries", "injuries_2026.parquet")}


def stats_for(row):
    out = []
    if row.pos == "QB":
        if not row.listed_qb:
            return out
        out += ["pass_yds", "pass_att"]
    if row.carries_4 >= 1:
        out += ["rush_yds", "carries"]
    if row.targets_4 >= 1 and row.pos != "QB":
        out += ["rec_yds", "rec", "targets"]
    return out + ["snaps"] if out else out


def records(d, now, currency):
    from labs.football import prospective as base
    bundle = pickle.loads(PL.CACHE.read_bytes()) if PL.CACHE.exists() else PL.fit_production()
    until = now + base.HORIZON
    files = current_files(base.refreshed)
    t = build_table(until=pd.Timestamp(until), **files)
    t = t[(t.season == base.SEASON) & t.played.isna() & (t.kick > now + timedelta(minutes=5)) & (t.kick <= until)]
    t = t.reset_index(drop=True)
    if not len(t):
        return []
    part = PL.predict_part(bundle["part"], t)
    hours = ((t.kick - pd.Timestamp(now)).dt.total_seconds() / 3600).to_numpy()
    use_rep = np.array([use_report_model(r, h) for r, h in zip(t.report == 1, hours)])
    t["p_play"] = np.where(use_rep, part["xgb_full"], part["xgb_noreport"])
    t["rep_model"] = use_rep
    preds = {}
    for stat in PL.SPEC:
        b = bundle[stat]
        out = PL.predict(b, t)
        preds[stat] = (out[b["primary"]], out["baseline"])

    t["stats"] = [stats_for(r) for r in t.itertuples()]
    t = t[t.stats.map(len) > 0]
    t = t.assign(day=[k.astimezone(ET).date() for k in t.kick], order=t.p_play * t.pct4)
    t = t.sort_values("order", ascending=False).groupby("day").head(PER_DAY)

    audit = {eid: audit_status(eid) for eid in ["NFL-E20", *dict.fromkeys(STAT_EXP.values())]}
    gap = games_without_stats(d, files["snaps_file"], files["stats_file"])
    stale = {tm: gid for gid, teams in gap.items() for tm in teams}
    if gap:
        currency += (" Completed games with a result but no snap counts or stat lines: "
                     + ", ".join(f"{g} ({'/'.join(tm)})" for g, tm in gap.items())
                     + "; player roles for those teams are stale (last four games exclude it).")
    qnote = qb_note(d, set(t.game_id))
    out = []
    for i, x in t.iterrows():
        dist = {"p_play": round(float(x.p_play), 4)}
        alt = {}
        for stat in x.stats:
            q, qb = clip_quantiles(stat, preds[stat][0][i]), clip_quantiles(stat, preds[stat][1][i])
            dist[stat] = {"mean": round(float(PL.qmean(q[None, :])[0]), 2),
                          **{f"q{int(round(level * 100)):02d}": round(float(q[j]), 2)
                             for j, level in enumerate(PL.Q) if 0.04 < level < 0.96}}
            alt[stat] = round(float(qb[PL.Q.tolist().index(0.5)]), 1)
        head = x.stats[0]
        status = "Out" if x.st_out else "Doubtful" if x.st_doubt else "Questionable" if x.st_q else "not listed"
        missing = ["forecast weather (neutral values used)", "inactives announced 90 minutes before kickoff"]
        if not x.rep_model:
            missing.append(f"week {x.week} final injury report (p_play from the no-report model; report features are "
                           f"used only within {FINAL_REPORT_HOURS} h of kickoff, when reports are final)")
        if x.team in stale:
            missing.append(f"stale roles: {stale[x.team]} has no snap counts or stat lines")
        factors = {"player": x["name"], "team": x.team, "opponent": x.opp, "position": x.pos, "report_status": status,
                   "expected_snap_share_last4": round(float(x.pct4), 3), "baseline_median": alt,
                   "stats_conditional_on_playing": True}
        if x.pos == "QB":
            factors["rho_with_top_receiver_yards"] = round(float(bundle["rho"]), 3)
        out.append({
            "kind": "player", "lab": "football", "sport": "nfl", "event_id": f"{x.game_id}:p{x.pid}",
            "event_start": x.kick.isoformat(),
            "description": f"{x['name']} ({x.team} vs {x.opp}), {base.SEASON} week {x.week}",
            "model_version": VERSION, "experiment_id": STAT_EXP[head], "information_cutoff": now.isoformat(),
            "distribution": dist,
            "assumptions": ["stat quantiles are conditional on at least one offensive snap; p_play is separate",
                            "roles carry over from the team's previous four games",
                            "the listed starting QB is used for passing"],
            "missing_information": missing,
            "limitations": ["audit status from research/audits (" + ", ".join(
                f"{e} {audit[e]}" for e in dict.fromkeys(["NFL-E20", *[STAT_EXP[s] for s in x.stats]])) + ")",
                            "players new to the team are not covered", qnote,
                            "research forecast, not betting advice"],
            "factors": factors, "data_completeness": currency})
    return out


def outcomes(pending, refreshed):
    files = current_files(refreshed)
    snap = pd.read_parquet(files["snaps_file"], columns=["game_id", "gsis_id", "offense_snaps"]).dropna(subset=["gsis_id"])
    st = pd.read_parquet(files["stats_file"], columns=["player_id", "game_id", *SRC.values()])
    st = st.rename(columns={v: k for k, v in SRC.items()}).drop_duplicates(["game_id", "player_id"])
    st = st.set_index(["game_id", "player_id"])
    snaps = {(r.game_id, r.gsis_id): r.offense_snaps for r in snap.itertuples()}
    ready = set(snap.game_id) & set(st.index.get_level_values(0))
    out = []
    for f in pending:
        game, pid = f["event_id"].split(":p")
        if game not in ready:
            continue
        n = float(snaps.get((game, pid), 0))
        res = {"played": n > 0, "snaps": n}
        line = st.loc[(game, pid)] if (game, pid) in st.index else None
        for k in SRC:
            res[k] = 0.0 if line is None else float(np.nan_to_num(line[k]))
        out.append((f["event_id"], res, f"{F.BASE}snap_counts + stats_player ({files['stats_file'].name})"))
    return out
