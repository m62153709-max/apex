"""NBA player records for the prospective plugin."""
import json

import numpy as np
import pandas as pd

from labs.basketball.phase2 import data as D, models as M, pipeline as P

LEVELS = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
QK = ["q05", "q10", "q25", "q50", "q75", "q90", "q95"]
MAX_RECORDS = 200
WINDOW_HOURS = 36
EXPERIMENT = "BB-E10"


def _summ(pmf):
    k = np.arange(pmf.shape[1])
    q = M.pmf_quantiles(pmf, LEVELS)
    return [{"mean": round(float(p @ k), 2), **{n: float(v) for n, v in zip(QK, row)}} for p, row in zip(pmf, q)]


def nba(games, players, inj, info, now, model):
    par = json.loads(M.PARAMS.read_text())
    tnow = pd.Timestamp(now)
    up = games[~games.completed & (games.status_type_name == "STATUS_SCHEDULED")
               & (games.tip > tnow + pd.Timedelta(minutes=10)) & (games.tip < tnow + pd.Timedelta(hours=WINDOW_HOURS))]
    if up.empty:
        return []
    f = P.frame(games, players, P.status_for(inj, games, 1, live_as_of=now), first_season=2019)
    done_ids = set(games.game_id[games.completed])
    tr = f[f.game_id.isin(done_ids)]
    te = f[f.game_id.isin(set(up.game_id))].reset_index(drop=True)
    if te.empty:
        return []
    pl = tr[tr.played == 1]
    pp = M.p_play(M.fit_pplay(tr), te)
    mm = M.reg().fit(pl[M.MINF], pl["min"])
    mhat = np.clip(mm.predict(te[M.MINF]), 1, 44)
    spread = M.fit_minutes_spread(mm.predict(pl[M.MINF]), pl["min"].to_numpy(float))
    nodes = M.minute_nodes(spread, mhat)
    dists, size = {}, {}
    for s in D.STATS:
        d, k = par["rate"][s]
        r_tr = M.rate(pl, s, d, k, par["prior"])
        size[s] = M.fit_size(pl[s].to_numpy(float), r_tr * pl["min"].to_numpy(float))
        dists[s] = _summ(M.pmf(M.rate(te, s, d, k, par["prior"]), nodes, size[s], M.KMAX[s]))
    mq = np.quantile(nodes, LEVELS, axis=1).T
    keep = np.argsort(-(pp * mhat))
    keep = [i for i in keep if pp[i] > 0.05][:MAX_RECORDS]
    meta = games.set_index("game_id")
    names = players.drop_duplicates("athlete_id", keep="last").set_index("athlete_id")
    status_name = {0: "not listed", 1: "Out", 2: "Doubtful", 3: "Questionable", 4: "Probable", 5: "Available"}
    report = info.get("official_pdf_utc") or info.get("latest_report_utc")
    out = []
    for i in keep:
        r = te.iloc[i]
        g = meta.loc[r.game_id]
        side, opp = ("home", "away") if r.home else ("away", "home")
        dist = {"p_play": round(float(pp[i]), 4)}
        for s in D.STATS:
            dist[s] = dists[s][i]
        dist["min"] = {"mean": round(float(nodes[i].mean()), 2), **{n: round(float(v), 1) for n, v in zip(QK, mq[i])}}
        out.append({"event_id": f"nba-{int(r.game_id)}:p{int(r.athlete_id)}", "sport": "nba", "kind": "player",
                    "lab": "basketball", "event_start": g.tip.isoformat(),
                    "description": f"{names.athlete_display_name[r.athlete_id]} ({g[side + '_display_name']}) vs {g[opp + '_display_name']}",
                    "model_version": model, "experiment_id": EXPERIMENT, "information_cutoff": now.isoformat(),
                    "distribution": dist,
                    "assumptions": ["Stat quantiles are conditional on playing; p_play is separate",
                                    "Minutes: boosted projection with empirical residual spread; stats: shrunk "
                                    "per-minute rate, negative binomial given minutes"],
                    "missing_information": ["confirmed starting lineups", "minute restrictions", "report changes after cutoff"],
                    "limitations": ["experiment unaudited", "Research forecast, not betting advice"],
                    "factors": {"injury_status": status_name[int(r.status)], "team_report_submitted": bool(r.submitted),
                                "projected_minutes": round(float(mhat[i]), 1), "teammate_new_vacated_minutes": round(float(r.newvac), 1)},
                    "data_completeness": f"Results through {games.tip[games.completed].max():%Y-%m-%dT%H:%MZ} tip-offs; "
                                         f"official injury report published {report}."})
    return out
