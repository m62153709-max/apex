"""Out-of-era (L1) check of box-score dependence on 2008-2011 (pre-registered; box scores 2006-2011 were never player-forecast targets).
Marginals: expanding-window empirical conditional quantiles given the player's EW mean (half-life 6 games), fitted on seasons < s (from 2006).
Copula / mixture parameters fitted on 2012-2017 PIT cells ONLY, frozen, then one look at 2008-2011.
uv run python -m labs.football.phase4.player.l1_dep fit|final"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from scipy.special import ndtri

from apex import RAW
from labs.football.phase4.player import common4 as C
from labs.football.phase4.player import depcore as D
from labs.football.phase4.player.dependence import boot

warnings.filterwarnings("ignore")
HL = 6
STAT = {"rec": "receptions", "rec_yds": "receiving_yards", "tgt": "targets", "car": "carries", "rush_yds": "rushing_yards", "att": "attempts", "pass_yds": "passing_yards"}
PAIRS = [("rec", "rec_yds", "tgt", 2.0), ("tgt", "rec", "tgt", 2.0), ("car", "rush_yds", "car", 4.0), ("att", "pass_yds", "att", 15.0)]
FITS, LOOK = list(range(2012, 2018)), [2008, 2009, 2010, 2011]
PAR = C.OUT / "l1_dep_params.json"
DONE = C.OUT / "l1_dep_look_done.json"
_cache = {}


def logs():
    if "L" in _cache:
        return _cache["L"]
    fr = []
    for y in range(2006, 2018):
        s = pd.read_parquet(RAW / "nfl" / f"stats_player_week_{y}.parquet", columns=["player_id", "position", "team", "season", "week", "game_id"] + list(STAT.values()))
        fr.append(s)
    L = pd.concat(fr, ignore_index=True).drop_duplicates(["game_id", "player_id"])
    L = L.rename(columns={v: k for k, v in STAT.items()}).fillna({k: 0 for k in STAT})
    L = L.sort_values(["player_id", "season", "week"]).reset_index(drop=True)
    g = L.groupby("player_id", sort=False)
    for k in STAT:
        L["ew_" + k] = g[k].transform(lambda x: x.ewm(halflife=HL, adjust=True).mean().shift())
    L["n_prior"] = g.cumcount()
    L["date"] = L.season.astype(str) + "_" + L.week.astype(str).str.zfill(2)
    _cache["L"] = L
    return L


def marg39(mu_tr, y_tr, mu_te, chunk=250):
    order = np.argsort(mu_tr)
    nb = int(np.clip(len(order) // chunk, 3, 20))
    chunks = np.array_split(order, nb)
    x = np.array([np.median(mu_tr[c]) for c in chunks])
    q = np.stack([np.quantile(y_tr[c], D.LV) for c in chunks])
    x, i = np.unique(x, return_index=True)
    q = q[i]
    out = np.stack([np.interp(mu_te, x, q[:, j]) for j in range(39)], 1)
    return np.maximum.accumulate(out, axis=1)


def pair_frames():
    L = logs()
    out = []
    for sx, sy, key, thr in PAIRS:
        base = L[(L["ew_" + key] >= thr) & (L.n_prior >= 3)]
        for s in range(2008, 2018):
            tr = base[base.season < s]
            te = base[base.season == s]
            if len(te) == 0:
                continue
            q1 = marg39(tr["ew_" + sx].to_numpy(float), tr[sx].to_numpy(float), te["ew_" + sx].to_numpy(float))
            q2 = marg39(tr["ew_" + sy].to_numpy(float), tr[sy].to_numpy(float), te["ew_" + sy].to_numpy(float))
            out.append(pd.DataFrame({"ptype": f"{sx}|{sy}", "season": s, "game_id": te.game_id.to_numpy(), "date": te.date.to_numpy(), "x": te[sx].to_numpy(float), "y": te[sy].to_numpy(float),
                                     "q1": list(q1), "q2": list(q2)}))
    # QB x top receiver
    qb = L[(L.position == "QB") & (L.ew_att >= 15) & (L.n_prior >= 3)].sort_values("att", ascending=False).groupby(["game_id", "team"]).head(1)
    rc = L[(L.ew_tgt >= 2) & (L.n_prior >= 3) & (L.position != "QB")].sort_values("ew_tgt", ascending=False).groupby(["game_id", "team"]).head(1)
    m = qb.merge(rc, on=["game_id", "team"], suffixes=("_q", "_r"))
    allq = L[(L.ew_att >= 15) & (L.n_prior >= 3)]
    allr = L[(L.ew_tgt >= 2) & (L.n_prior >= 3)]
    for s in range(2008, 2018):
        te = m[m.season_q == s]
        if len(te) == 0:
            continue
        tq, tr_ = allq[allq.season < s], allr[allr.season < s]
        q1 = marg39(tq.ew_pass_yds.to_numpy(float), tq.pass_yds.to_numpy(float), te.ew_pass_yds_q.to_numpy(float))
        q2 = marg39(tr_.ew_rec_yds.to_numpy(float), tr_.rec_yds.to_numpy(float), te.ew_rec_yds_r.to_numpy(float))
        out.append(pd.DataFrame({"ptype": "qb_recyds", "season": s, "game_id": te.game_id.to_numpy(), "date": te.date_q.to_numpy(), "x": te.pass_yds_q.to_numpy(float),
                                 "y": te.rec_yds_r.to_numpy(float), "q1": list(q1), "q2": list(q2)}))
    P = pd.concat(out, ignore_index=True)
    rng = np.random.default_rng(5)
    P["u"] = D.pit(P.x.to_numpy(float), np.stack(P.q1.to_numpy()), rng)
    P["v"] = D.pit(P.y.to_numpy(float), np.stack(P.q2.to_numpy()), rng)
    P["cell"] = D.cell_of(P.u.to_numpy(), P.v.to_numpy())
    return P


def fit():
    P = pair_frames()
    par = {}
    for pt, d in P[P.season.isin(FITS)].groupby("ptype"):
        par[pt] = {"rho": D.fit_gc(d.cell.to_numpy()), "mix": D.fit_mix(d.cell.to_numpy()), "n": int(len(d))}
    PAR.write_text(json.dumps({"fit_seasons": FITS, "params": par}, indent=1))
    print(par)


def final():
    assert not DONE.exists(), "the one look has been used"
    par = json.loads(PAR.read_text())["params"]
    P = pair_frames()
    res = {"pairs": {}}
    rows = []
    for pt, d in P[P.season.isin(LOOK)].groupby("ptype"):
        pr = par[pt]
        d = d.copy()
        c = d.cell.to_numpy()
        d["ls_ind"] = D.cell_logscore(c, "ind", None)
        d["ls_gc"] = D.cell_logscore(c, "gc", pr["rho"])
        d["ls_mix"] = D.cell_logscore(c, "mix", tuple(pr["mix"]))
        tr = P[(P.ptype == pt) & P.season.isin(FITS)]
        sx, sy = float(tr.x.std()) + 1e-9, float(tr.y.std()) + 1e-9
        qx, qy = np.stack(d.q1.to_numpy()), np.stack(d.q2.to_numpy())
        for nm, kind, p_ in (("ind", "ind", None), ("gc", "gc", pr["rho"]), ("mix", "mix", tuple(pr["mix"]))):
            d["es_" + nm] = D.energy(qx, qy, d.x.to_numpy(float), d.y.to_numpy(float), sx, sy, kind, p_, np.random.default_rng(9))
        own = D.fit_gc(c)       # in-window rho, descriptive only
        r = {"n": len(d), "rho_frozen": pr["rho"], "mix_frozen": pr["mix"], "rho_in_window": own,
             "ls_ind": float(d.ls_ind.mean()), "ls_gc": float(d.ls_gc.mean()), "ls_mix": float(d.ls_mix.mean()),
             "gc_ind_ls": boot((d.ls_gc - d.ls_ind).to_numpy(), d), "mix_gc_ls": boot((d.ls_mix - d.ls_gc).to_numpy(), d),
             "gc_ind_es": boot((d.es_gc - d.es_ind).to_numpy(), d), "mix_gc_es": boot((d.es_mix - d.es_gc).to_numpy(), d)}
        res["pairs"][pt] = r
        rows.append(d.assign(ptype=pt))
        print(pt, r["n"], round(r["gc_ind_ls"]["mean"], 4), [round(x, 4) for x in r["gc_ind_ls"]["ci95"]], round(r["mix_gc_ls"]["mean"], 4), round(r["gc_ind_es"]["mean"], 4), r["rho_frozen"], r["rho_in_window"], flush=True)
    ps = {k: v["gc_ind_ls"]["p"] for k, v in res["pairs"].items()}
    order = sorted(ps, key=ps.get)
    run = 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        res["pairs"][k]["holm_gc_ind"] = run
    json.dump(res, open(C.OUT / "dep_l1_results.json", "w"), indent=1, default=float)
    pd.concat(rows)[["ptype", "season", "game_id", "date", "x", "y", "cell", "ls_ind", "ls_gc", "ls_mix"]].to_parquet(C.OUT / "dep_l1_cells.parquet")
    DONE.write_text(json.dumps({"looked": LOOK}))


if __name__ == "__main__":
    {"fit": fit, "final": final}[sys.argv[1]]()
