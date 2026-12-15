"""Score models on one season: conditional (true minutes) and unconditional (Phase II p_play x GBM minute nodes).
Saves per-row CRPS/log score and the unconditional pmfs of the reported models.
usage: python -m labs.basketball.phase3.perf.score 2023 2024"""
import sys
import numpy as np, pandas as pd
from scipy.special import gammaln
from labs.basketball.phase2 import research as R, exp_player as E, models as M
from labs.basketball.phase3.perf import core as C, evalu as V

KM = M.KMAX
NF = 256


def bb_table(alpha, beta, Ka, Kk):
    a = np.arange(Ka)[None, :, None]
    k = np.arange(Kk)[None, None, :]
    al, be = alpha[:, None, None], beta[:, None, None]
    lp = C.bb_ll(k, a, al, be)
    valid = k <= a
    return np.where(valid, np.exp(np.where(valid, lp, -50)), 0.0)


def att_pmf(rate, nodes, phi, Ka):
    """(n,Q,Ka) NB pmf of attempts, tail folded into the last bin."""
    n, Q = nodes.shape
    mu = (rate[:, None] * nodes).reshape(-1)
    p = V.nb_pmf(mu, np.repeat(phi, Q), Ka).reshape(n, Q, Ka)
    return p


def makes_pmf(att, G):
    return np.einsum("nqa,nak->nqk", att, G)


def decomp_pmf(o, nodes, targets=("pts", "fg3m"), chunk=1500):
    """Points / 3PM pmfs from attempts x Beta-Binomial makes (conditionally independent given minutes nodes)."""
    n = len(nodes)
    res = {t: np.zeros((n, KM[t])) for t in targets}
    for i in range(0, n, chunk):
        sl = slice(i, i + chunk)
        nd = nodes[sl]
        a3 = att_pmf(o["fg3a_rate"][sl], nd, o["fg3a_phi"][sl], 26)
        m3 = makes_pmf(a3, bb_table(o["p3_alpha"][sl], o["p3_beta"][sl], 26, 26))
        if "fg3m" in targets:
            x = m3.mean(1)[:, :KM["fg3m"]]
            x[:, -1] += np.clip(1 - x.sum(1), 0, None)
            res["fg3m"][sl] = x
        if "pts" in targets:
            af = att_pmf(o["fta_rate"][sl], nd, o["fta_phi"][sl], 31)
            mf = makes_pmf(af, bb_table(o["ft_alpha"][sl], o["ft_beta"][sl], 31, 31))
            a2 = att_pmf(o["a2_rate"][sl], nd, o["a2_phi"][sl], 36)
            m2 = makes_pmf(a2, bb_table(o["p2_alpha"][sl], o["p2_beta"][sl], 36, 36))
            q = nd.shape[1]
            F = np.zeros((len(nd), q, NF), complex)
            ft = np.zeros((len(nd), q, NF)); ft[..., :31] = mf
            p2 = np.zeros_like(ft); p2[..., 0:72:2] = m2
            p3 = np.zeros_like(ft); p3[..., 0:78:3] = m3
            prod = np.fft.rfft(ft, axis=-1) * np.fft.rfft(p2, axis=-1) * np.fft.rfft(p3, axis=-1)
            full = np.fft.irfft(prod, NF, axis=-1).mean(1)
            full = np.clip(full, 0, None)
            K = KM["pts"]
            x = full[:, :K].copy()
            x[:, -1] += np.clip(full[:, K - 1:].sum(1) - full[:, K - 1], 0, None)
            res["pts"][sl] = x / x.sum(1, keepdims=True)
    return res


def season(s, models_by_stat, store):
    f1 = R.frame_at(1)
    te = f1[f1.season == s].reset_index(drop=True)
    keep = E.one_row_per_player(te)
    ref = np.load(C.P3 / f"p2ref_{s}.npz")
    tbl = pd.read_pickle(R.OUT / f"season_tables_{s}.pkl")
    pp = tbl["pp"]["p__xgb"].to_numpy(float)
    fo = pd.read_parquet(C.P3 / f"fold_{s}.parquet").drop_duplicates(["game_id", "athlete_id"])
    key = pd.DataFrame({"game_id": te.game_id.to_numpy(), "athlete_id": te.athlete_id.to_numpy(), "i": np.arange(len(te))})
    fo = key.merge(fo, on=["game_id", "athlete_id"], how="left", validate="m:1")
    ok = keep & fo["full__pts__rate"].notna().to_numpy()
    idx = np.flatnonzero(ok)
    y = {st: te[st].to_numpy(float)[idx] for st in C.STATS}
    mins = te["min"].to_numpy(float)[idx]
    played = te.played.to_numpy()[idx] == 1
    nodes = ref["nodes_gbm"][idx][:, 1::2].astype(float)
    ppi = pp[idx]
    out = {"rows": pd.DataFrame({"game_id": te.game_id.to_numpy()[idx], "athlete_id": te.athlete_id.to_numpy()[idx],
                                 "tip": te.tip.to_numpy()[idx], "season": s, "played": played.astype(int)}), "scores": {}, "pmf": {}}
    o = {c: fo[c].to_numpy(float)[idx] for c in fo.columns if "__" in c}
    dec = {}
    comp = {"fg3a_rate": o["full__fg3a__rate"], "fg3a_phi": o["full__fg3a__phi"], "fta_rate": o["full__fta__rate"],
            "fta_phi": o["full__fta__phi"], "a2_rate": o["full__a2__rate"], "a2_phi": o["full__a2__phi"]}
    for nm in ("ft", "p2", "p3"):
        comp[f"{nm}_alpha"], comp[f"{nm}_beta"] = o[f"full__{nm}__alpha"], o[f"full__{nm}__beta"]
    for mode in ("cond", "unc"):
        nd = mins[:, None] if mode == "cond" else nodes
        d = decomp_pmf(comp, nd)
        for t in d:
            dec[(mode, t)] = d[t]
    for st in C.STATS:
        rate_sets = {"p2base": (ref[f"base_rate_{st}"][idx], np.full(len(idx), 1 / float(ref[f"base_size_{st}"]))),
                     "p2boost": (ref[f"boost_rate_{st}"][idx], np.full(len(idx), 1 / float(ref[f"boost_size_{st}"])))}
        for name in models_by_stat(st):
            if f"{name}__{st}__rate" in o:
                rate_sets[name] = (o[f"{name}__{st}__rate"], o[f"{name}__{st}__phi"])
        K = KM[st]
        for mode in ("cond", "unc"):
            pm = {}
            for name, (r, ph) in rate_sets.items():
                if mode == "cond":
                    pm[name] = V.nb_pmf(r * mins, ph, K)
                else:
                    pm[name] = V.uncond(V.nb_pmf_nodes(r, nodes, ph, K), ppi)
            if (mode, st) in dec:
                pm["decomp"] = dec[(mode, st)] if mode == "cond" else V.uncond(dec[(mode, st)].copy(), ppi)
            sel = played if mode == "cond" else np.ones(len(idx), bool)
            for name, p in pm.items():
                sc = V.score(y[st][sel], p[sel])
                out["scores"][(mode, st, name)] = (np.flatnonzero(sel), sc["crps"], sc["logs"], {k: v for k, v in sc["cov"].items()},
                                                   V.pit_hist(y[st][sel], p[sel]))
                if mode == "unc" and name in store(st):
                    out["pmf"][(st, name)] = p.astype(np.float32)
        print(s, st, flush=True)
    out["y"] = y
    pd.to_pickle(out, C.P3 / f"scored_{s}.pkl")


def models_by_stat(st):
    base = ["full", "simple"]
    return base + (["no_pool", "no_dyn", "no_opp", "no_usage", "no_pdisp"] if st in ("pts", "ast") else []) + (["usage_raw"] if st == "pts" else [])


def store(st):
    return ["p2boost", "simple", "full", "decomp", "p2base"]


if __name__ == "__main__":
    for s in [int(a) for a in sys.argv[1:]]:
        season(s, models_by_stat, store)
