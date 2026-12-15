"""Run and score the structural model.   uv run python -m labs.football.phase3.workload.run <tag> <val|test> [hp json]"""
import json
import sys

import numpy as np
import pandas as pd

from apex import metrics as Mx
from labs.football.phase3.workload import baseline as B
from labs.football.phase3.workload import model as M
from labs.football.phase3.workload.common import COUNT, OUT, P2ID, Q, SPEC, TEST, VAL

STATS = list(SPEC)


def simulate(tag, seasons, hp, R=None, E=None):
    R = R if R is not None else M.prep_all()
    E = E if E is not None else pd.read_parquet(OUT / "event_counts.parquet")
    for s in seasons:
        f = OUT / f"sim_{tag}_{s}.parquet"
        if f.exists():
            continue
        res, par, pairs = M.run_season(R, E, s, hp)
        pairs.to_parquet(OUT / f"pairs_{tag}_{s}.parquet")
        res["q9"], res["q39"] = res.q9.map(list), res.q39.map(list)
        if "pmf" in res:
            res["pmf"] = res.pmf.map(lambda x: list(x) if isinstance(x, np.ndarray) else None)
        res.to_parquet(f)
        print(tag, s, len(res), flush=True)
    return R


def load_sim(tag, seasons):
    return pd.concat([pd.read_parquet(OUT / f"sim_{tag}_{s}.parquet") for s in seasons], ignore_index=True)


def baseline_preds(R, seasons):
    cfg = json.loads((OUT / "baseline_config.json").read_text())
    out = {}
    for st in STATS:
        mask = (R.season.isin(seasons)).to_numpy() & np.asarray(R["pop_" + st])
        q, mu = B.predict(R, st, cfg[st], mask, None)
        d = R.loc[mask, ["event_id"]].copy()
        d["q_base"] = list(q[mask])
        d["mu_base"] = mu[mask]
        out[st] = d
    return out


def p2_preds(st):
    p = pd.read_parquet(f"artifacts/predictions/{P2ID[st]}.parquet")
    prim = json.loads(open("labs/football/phase2/players_config.json").read())["stats"][st]["primary"]
    return p[["event_id", "q__baseline", f"q__{prim}"]].rename(columns={"q__baseline": "q_p2base", f"q__{prim}": "q_p2prim"}).drop_duplicates("event_id")


def table(R, tag, seasons, with_p2=True):
    """Per-stat frame (conditional on playing) with y and quantiles of every model, for scoring."""
    sim = load_sim(tag, seasons)
    bp = baseline_preds(R, seasons)
    out = {}
    for st in STATS:
        d = R[R["pop_" + st].to_numpy() & (R.played == 1).to_numpy() & R.season.isin(seasons).to_numpy()][["event_id", "season", "date", "game_id", "pos", f"y_{st}", "p_play"]]
        d = d.rename(columns={f"y_{st}": "y"})
        s = sim[sim.stat == st][["event_id", "q9", "q39", "mean"] + (["pmf"] if st in COUNT else [])].rename(columns={"q9": "q_sim", "q39": "q39_sim", "mean": "mean_sim"})
        if st in COUNT:
            s = s.rename(columns={"pmf": "pmf_sim"})
        d = d.merge(s, on="event_id").merge(bp[st], on="event_id")
        if with_p2:
            d = d.merge(p2_preds(st), on="event_id", how="left")
        out[st] = d
    return out


def crps_of(d, col):
    return Mx.quantile_crps_each(d.y.to_numpy(float), np.stack(d[col].to_numpy()), Q)


def summarize(tabs, models=("q_sim", "q_base", "q_p2base", "q_p2prim")):
    rows = []
    for st, d in tabs.items():
        r = {"stat": st, "n": len(d)}
        for m in models:
            if m in d and d[m].notna().all():
                r[m] = float(crps_of(d, m).mean())
                q = np.stack(d[m].to_numpy())
                r["cov80_" + m] = float(np.mean((d.y >= q[:, 1]) & (d.y <= q[:, 7])))
        rows.append(r)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    tag, split = sys.argv[1], sys.argv[2]
    hp = {**M.DEFAULT_HP, **(json.loads(sys.argv[3]) if len(sys.argv) > 3 else {})}
    seasons = VAL if split == "val" else TEST
    R = simulate(tag, seasons, hp)
    pd.set_option("display.width", 250)
    print(summarize(table(R, tag, seasons, with_p2=(split != "x"))).round(4).to_string())
