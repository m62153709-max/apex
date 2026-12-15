"""Joint PRA (+3PM) evaluation: independence vs Gaussian copula, correlation recovery.
usage: python -m labs.basketball.phase3.perf.pra <corr_season> <eval seasons...>   (corr estimated on corr_season only)"""
import sys, json
import numpy as np, pandas as pd
from apex.metrics import pmf_scores
from labs.basketball.phase2 import research as R, exp_player as E
from labs.basketball.phase2 import joint as J
from labs.basketball.phase3.perf import core as C, copula as K, evalu as V

CHOICE = {"pts": "decomp", "reb": "full", "ast": "full", "fg3m": "decomp"}


def cond_pmfs(s, name_map=CHOICE):
    o = pd.read_pickle(C.P3 / f"scored_{s}.pkl")
    f1 = R.frame_at(1)
    te = f1[f1.season == s].reset_index(drop=True)
    keep = E.one_row_per_player(te)
    tbl = pd.read_pickle(R.OUT / f"season_tables_{s}.pkl")
    pp_all = tbl["pp"]["p__xgb"].to_numpy(float)
    rows = o["rows"]
    k = pd.DataFrame({"game_id": te.game_id.to_numpy(), "athlete_id": te.athlete_id.to_numpy(), "pp": pp_all})[keep]
    pp = rows[["game_id", "athlete_id"]].merge(k, on=["game_id", "athlete_id"], how="left").pp.to_numpy()
    pm = {}
    for st in K.ST:
        p = o["pmf"][(st, name_map[st])].astype(float)
        c = p.copy()
        c[:, 0] -= (1 - pp)
        c = np.clip(c, 0, None) / np.clip(pp[:, None], 1e-6, None)
        pm[st] = c / c.sum(1, keepdims=True)
    return o, pm, pp, tbl


def main(cs, evs):
    rng = np.random.default_rng(0)
    o, pm, pp, _ = cond_pmfs(cs)
    pl = o["rows"].played.to_numpy() == 1
    Z = np.column_stack([K.rand_z(o["y"][st][pl], pm[st][pl], rng) for st in K.ST])
    corr = K.corr_from_z(Z)
    res = {"corr_season": cs, "corr": corr.tolist()}
    for s in evs:
        o, pm, pp, tbl = cond_pmfs(s)
        y = {st: o["y"][st] for st in K.ST}
        yp = y["pts"] + y["reb"] + y["ast"]
        n = len(yp)
        flag = np.random.default_rng(1).random((n, 300)) < pp[:, None]   # participation drawn per sample
        out = {}
        for name, cm in (("copula", corr), ("independent", np.eye(len(K.ST)))):
            samp = K.sample_pra(pm, cm, S=300, seed=2)
            x = samp[:, :, :3].sum(2).astype(float) * flag
            q = x.shape[1] // 4   # pair draws from the first (non-antithetic) half only
            crps = np.abs(x - yp[:, None]).mean(1) - 0.5 * np.abs(x[:, :q] - x[:, q:2 * q]).mean(1)
            out[name] = crps
            # correlation recovery on played rows: sampled vs observed
            sm = samp[:20000][flag[:20000]][::7]
            out[name + "_corr"] = np.corrcoef(sm.T).tolist()
        pl = o["rows"].played.to_numpy() == 1
        out["observed_corr"] = np.corrcoef(np.column_stack([y[st][pl] for st in K.ST]).T).tolist()
        # Phase II comparators (unconditional pmfs saved in season tables, same row order via keep)
        f1 = R.frame_at(1); te = f1[f1.season == s].reset_index(drop=True); keep = E.one_row_per_player(te)
        j = tbl["joint"][keep].reset_index(drop=True)
        key = te[keep][["game_id", "athlete_id"]].reset_index(drop=True)
        idx = o["rows"][["game_id", "athlete_id"]].merge(key.assign(i=np.arange(len(key))), on=["game_id", "athlete_id"], how="left").i.to_numpy()
        for nm in ("independent", "shared_minutes_gamma", "direct_total_nb"):
            p = np.stack(j["pmf__" + nm].to_numpy())[idx]
            out["p2_" + nm] = pmf_scores(yp.astype(int), p)[0]
        res[s] = {k2: (float(np.mean(v)) if k2.startswith(("copula", "independent", "p2_")) and not k2.endswith("_corr") else v)
                  for k2, v in out.items()}
        pd.to_pickle({"crps": {k2: v for k2, v in out.items() if not k2.endswith("corr") and k2 != "observed_corr"}}, C.P3 / f"pra_rows_{s}.pkl")
        print(s, {k2: round(v, 4) for k2, v in res[s].items() if isinstance(v, float)}, flush=True)
    (C.P3 / f"pra_{'_'.join(map(str, evs))}.json").write_text(json.dumps(res, default=float, indent=1))


if __name__ == "__main__":
    main(int(sys.argv[1]), [int(a) for a in sys.argv[2:]])
