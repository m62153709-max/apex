"""Out-of-era replication of the NFL key-number margin reweight (pre-registered: research/reports/nfl_player_phase4_prereg.md).

uv run python -m labs.football.phase4.player.keynum fit     # fits ratios on 2008-2017 only, dev check on 2018-2021 (seen), writes keynum_ratio.json
uv run python -m labs.football.phase4.player.keynum final   # ONE look on 2000-2002 (refuses to run twice)
"""
import json
import sys
import warnings

import numpy as np
from scipy.stats import skellam

from apex import metrics as M
from labs.football.phase3.team import build as B, common3 as K, discrete as DS, evalcore as EV
from labs.football.phase4.player import common4 as C

warnings.filterwarnings("ignore")
MOFF, TN = EV.MOFF, EV.TN
FIT, DEV, LOOK = list(range(2008, 2018)), [2018, 2019, 2020, 2021], [2000, 2001, 2002]
KEYS = (3, 6, 7, 10, 14)
RATIO = C.OUT / "keynum_ratio.json"
DONE = C.OUT / "keynum_look_done.json"


def setup():
    g, _ = B.base()
    ok, ym, yt = K.outcomes(g)
    run = B.run("noqb", 2017, "oracle")
    return g, ym, run


def ratios(pm_tr, y_tr):
    r = EV.keynumber_reweight(pm_tr, y_tr, np.ones((1, TN)) / TN)       # not used for the value
    cnt = np.bincount(np.clip(y_tr + MOFF, 0, TN - 1), minlength=TN) + 0.5
    exp_ = pm_tr.sum(0) + 0.5
    r = cnt / cnt.sum() / (exp_ / exp_.sum())
    far = np.abs(np.arange(TN) - MOFF) > 28
    r[far] = 1.0
    r5 = np.ones(TN)
    for k in KEYS:
        i = [MOFF + k, MOFF - k]
        r5[i] = (cnt[i].sum() / cnt.sum()) / (exp_[i].sum() / exp_.sum())
    return r, r5


def apply(pm, r):
    o = pm * r[None, :]
    return o / o.sum(1, keepdims=True)


def moments(run, g, sel):
    W, MM, VM, MT, VT = EV.comp_arrays([run["comps"][i] for i in np.where(sel)[0]])
    s_m = run["params"]["s_m"]
    mean = (W * MM).sum(1)
    var = (W * (VM + s_m ** 2 + (MM - mean[:, None]) ** 2)).sum(1)
    return mean, var


def skellam_pmf(mean, var):
    k = np.arange(-MOFF, MOFF + 1)[None, :]
    mu1 = (var + mean) / 2
    mu2 = (var - mean) / 2
    p = skellam.pmf(k, mu1[:, None], mu2[:, None])
    p = np.clip(p, 1e-12, None)
    return p / p.sum(1, keepdims=True)


def models(run, g, sel, r, r5):
    pm, _ = K.ssm_pmfs(run, g, sel)
    mean, var = moments(run, g, sel)
    return {"gauss": pm, "key": apply(pm, r), "key5": apply(pm, r5), "skellam": skellam_pmf(mean, var)}, mean


def evaluate(seasons, g, ym, run, r, r5):
    sel = K.season_mask(g, seasons)
    P, mean = models(run, g, sel, r, r5)
    y = ym[sel]
    S = {k: EV.summarize(y, np.zeros_like(y), p, np.ones((len(y), TN)) / TN) for k, p in P.items()}
    cl = K.cluster(g, sel)
    gid = np.arange(sel.sum()).astype(str)
    out = {"n": int(sel.sum()), "levels": {k: {"ls": float(S[k].ls_m.mean()), "crps": float(S[k].crps_m.mean()), "ll": float(np.nanmean(S[k].ll))} for k in P}}
    res = {}
    for a, b in (("key", "gauss"), ("key", "skellam"), ("key", "key5"), ("skellam", "gauss"), ("key5", "gauss")):
        d = (S[a].ls_m - S[b].ls_m).to_numpy()
        c = (S[a].crps_m - S[b].crps_m).to_numpy()
        w = (S[a].ll - S[b].ll).to_numpy()
        b1, b2 = EV.boot(d, cl), EV.boot(d, gid)
        res[f"{a}-{b}"] = {"ls": {"mean": b1["mean"], "ci95": [min(b1["ci95"][0], b2["ci95"][0]), max(b1["ci95"][1], b2["ci95"][1])],
                                  "p": max(b1["p"], b2["p"]), "sd": float(d.std())},
                           "crps": EV.boot(c, cl), "ll": EV.boot(w, cl)}
    out["diff"] = res
    out["seasons"] = seasons
    out["freq"] = {str(k): float(np.mean(np.abs(y) == k)) for k in (1, 2, 3, 4, 6, 7, 10, 14)}
    return out, sel, P, y


def main_fit():
    g, ym, run = setup()
    trs = K.season_mask(g, FIT)
    pm_tr, _ = K.ssm_pmfs(run, g, trs)
    r, r5 = ratios(pm_tr, ym[trs])
    # sanity: identical to evalcore recipe
    chk = EV.keynumber_reweight(pm_tr, ym[trs], pm_tr[:5])
    assert np.allclose(chk, apply(pm_tr[:5], r)), "ratio recipe differs from E36"
    RATIO.write_text(json.dumps({"fit_seasons": FIT, "base": "ssm_noqb_2017_oracle", "keys5": KEYS, "ratio": r.tolist(), "ratio5": r5.tolist(),
                                 "n_fit_games": int(trs.sum()), "moff": MOFF}, indent=1))
    out, *_ = evaluate(DEV, g, ym, run, r, r5)
    (C.OUT / "keynum_dev_2018_21.json").write_text(json.dumps(out, indent=1, default=float))
    print("DEV (seen validation seasons, code check only)", json.dumps({k: v["ls"] for k, v in out["diff"].items()}, default=float))
    print(out["levels"])


def main_final():
    assert not DONE.exists(), "the one look has been used"
    j = json.loads(RATIO.read_text())
    g, ym, run = setup()
    r, r5 = np.array(j["ratio"]), np.array(j["ratio5"])
    out, sel, P, y = evaluate(LOOK, g, ym, run, r, r5)
    # reference era frequencies (fit window and E36 test) for the era table
    for nm, ss in (("fit_2008_17", FIT), ("test_2022_26", list(range(2022, 2027)))):
        s2 = K.season_mask(g, ss)
        out["freq_" + nm] = {str(k): float(np.mean(np.abs(ym[s2]) == k)) for k in (1, 2, 3, 4, 6, 7, 10, 14)}
    # model-expected frequencies in the look window
    out["exp_freq_gauss"] = {str(k): float(P["gauss"][:, MOFF + k].mean() + P["gauss"][:, MOFF - k].mean()) for k in (1, 2, 3, 4, 6, 7, 10, 14)}
    out["exp_freq_key"] = {str(k): float(P["key"][:, MOFF + k].mean() + P["key"][:, MOFF - k].mean()) for k in (1, 2, 3, 4, 6, 7, 10, 14)}
    # Holm over the family of three
    ps = {k: out["diff"][k]["ls"]["p"] for k in ("key-gauss", "key-skellam", "key-key5")}
    order = sorted(ps, key=ps.get)
    adj, run_max = {}, 0.0
    for i, k in enumerate(order):
        run_max = max(run_max, min(1.0, (len(order) - i) * ps[k]))
        adj[k] = run_max
    out["holm"] = adj
    out["game_ids"] = g.game_id.to_numpy()[sel].tolist()
    out["per_game"] = {k: (-np.log(np.maximum(P[k][np.arange(len(y)), y + MOFF], 1e-300))).tolist() for k in P}
    out["y"] = y.tolist()
    (C.OUT / "keynum_final_2000_02.json").write_text(json.dumps(out, indent=1, default=float))
    DONE.write_text(json.dumps({"looked": LOOK}))
    print(json.dumps({k: v for k, v in out.items() if k not in ("game_ids", "per_game", "y")}, indent=1, default=float))


if __name__ == "__main__":
    {"fit": main_fit, "final": main_final}[sys.argv[1]]()
