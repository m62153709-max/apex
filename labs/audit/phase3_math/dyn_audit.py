"""Audit MATH-E26..E30. (1) own rescoring from saved predictions (closed-form Gaussian CRPS / log loss, day+week clusters);
(2) future-perturbation test of kf and Elo passes (outcomes after the val/test boundary randomised: earlier predictions identical);
(3) filter pass reproduces the saved test predictions from the saved fit-B parameters; (4) NFL kf_dyn refit with current code
(two starts) to check the pre-fix NFL run (E27 saved 02:55, before statespace/exp_dynamic were changed at 12:57).
uv run python -m labs.audit.phase3_math.dyn_audit [rescore|leak|nfl]"""
import json, sys, math
import numpy as np, pandas as pd
from scipy.stats import norm
from apex import ROOT
from labs.mathematics.phase3 import data as D, common3 as C
from labs.mathematics.phase3.lib import statespace as ss
OUT = ROOT / "labs/audit/phase3_math"
EID = {"nba": "MATH-E26", "nfl": "MATH-E27", "mlb": "MATH-E28", "atp": "MATH-E29", "wta": "MATH-E30"}
MIN = {"nba": 0.02, "nfl": 0.03, "mlb": 0.007, "atp": 0.001, "wta": 0.001}

def crps_g(y, m, s):
    z = (y - m) / s
    return s * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / math.sqrt(math.pi))

def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))

def boot(diff, cl, B=4000, seed=11):
    _, inv = np.unique(np.asarray(cl).astype(str), return_inverse=True)
    s, c = np.bincount(inv, weights=diff), np.bincount(inv).astype(float)
    k = len(s); rng = np.random.default_rng(seed); j = rng.integers(0, k, (B, k))
    b = s[j].sum(1) / c[j].sum(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return dict(mean=float(diff.mean()), lo=float(lo), hi=float(hi), k=int(k), p=float(min(1, 2 * min((b <= 0).mean(), (b >= 0).mean()) + 1 / B)))

def rescore():
    res = {}
    for sp, e in EID.items():
        d = pd.read_parquet(ROOT / f"artifacts/predictions/{e}.parquet")
        out = {}
        for part in ("val", "test"):
            t = d[d.split == part]
            y = t.y.to_numpy(float)
            names = [c[4:] for c in t.columns if c.startswith("mu__")] or [c[3:] for c in t.columns if c.startswith("p__")]
            L = {n: (crps_g(y, t[f"mu__{n}"].to_numpy(float), t[f"sigma__{n}"].to_numpy(float)) if sp in ("nba", "nfl", "mlb") else ll(y, t[f"p__{n}"].to_numpy(float))) for n in names}
            day = pd.to_datetime(t.event_time, utc=True).dt.strftime("%Y-%m-%d").to_numpy()
            week = pd.to_datetime(t.event_time, utc=True).dt.strftime("%G-%V").to_numpy()
            o = {"n": len(t), "means": {n: float(v.mean()) for n, v in L.items()}, "vs": {}}
            for n in names:
                if n == "kf_dyn": continue
                o["vs"][n] = {"day": boot(L["kf_dyn"] - L[n], day), "week": boot(L["kf_dyn"] - L[n], week)}
            if part == "test":
                o["by_season"] = {int(s): float((L["kf_dyn"] - L["elo"])[t.season.to_numpy() == s].mean()) for s in sorted(t.season.unique())}
                # kf_dyn vs the better of elo/elo_crps on val (pre-registered "stronger on validation")
            res.setdefault(sp, {})[part] = o
        v = res[sp]["val"]["means"]
        res[sp]["strong_elo_on_val"] = "elo" if ("elo_crps" not in v or v["elo"] <= v["elo_crps"]) else "elo_crps"
        se = res[sp]["strong_elo_on_val"]
        print(sp, "test kf_dyn-elo", {k: round(x, 5) for k, x in res[sp]["test"]["vs"]["elo"]["day"].items()}, "| strong elo on val:", se,
              "test kf_dyn-strongElo %.5f" % res[sp]["test"]["vs"][se]["day"]["mean"], "min", MIN[sp])
    json.dump(res, open(OUT / "dyn_rescore.json", "w"), indent=1)

def leak(sports=("nfl", "atp")):
    res = {}
    for sp in sports:
        d, names = D.load(sp)
        kind, n = D.KIND[sp], len(names)
        fb = json.loads((C.RES / f"{EID[sp]}_fits.json").read_text())["B"]
        prm = ss.Params(**{k: fb["kf_dyn"][k] for k in ("q", "r", "hfa", "rho", "tau", "p0")})
        e = fb["elo"]
        arr = (d.a.to_numpy(), d.b.to_numpy(), d.y.to_numpy(float), d.home.to_numpy(), d.season.to_numpy())
        cut = (d.split == "test").to_numpy()
        y2 = arr[2].copy()
        rng = np.random.default_rng(3)
        if kind == "gaussian":
            y2[cut] = rng.permutation(y2[cut]) + rng.normal(0, 30, cut.sum())
        else:
            y2[cut] = rng.integers(0, 2, cut.sum())
        def passes(y):
            if kind == "gaussian":
                m, v = ss.run_gaussian(arr[0], arr[1], y, arr[3], arr[4], n, prm)
            else:
                m, _, _ = ss.run_logistic(arr[0], arr[1], y, arr[3], arr[4], n, prm); v = None
            el = ss.run_elo(arr[0], arr[1], y, arr[3], arr[4], n, e["K"], e["rho"], e["hfa"], e["c"], kind=kind)
            return m, v, el
        m0, v0, e0 = passes(arr[2]); m1, v1, e1 = passes(y2)
        pre = ~cut
        first_test = np.argmax(cut)
        # first test game itself: its prediction must not depend on its own outcome; compare predictions row by row everywhere up to AND incl. first test row
        upto = np.arange(len(d)) <= first_test
        r = {"max_diff_pre_test_kf_mean": float(np.abs(m0[upto] - m1[upto]).max()), "max_diff_pre_test_elo": float(np.abs(e0[upto] - e1[upto]).max()),
             "max_diff_pre_test_var": float(np.abs(v0[upto] - v1[upto]).max()) if v0 is not None else 0.0}
        # reproduce saved test predictions
        sv = pd.read_parquet(ROOT / f"artifacts/predictions/{EID[sp]}.parquet"); sv = sv[sv.split == "test"].set_index("event_id")
        tt = d[cut].event_id.to_numpy()
        if kind == "gaussian":
            r["saved_vs_recomputed_mu_kf_dyn_maxabs"] = float(np.abs(sv.loc[tt, "mu__kf_dyn"].to_numpy() - m0[cut]).max())
            r["saved_vs_recomputed_sig_kf_dyn_maxabs"] = float(np.abs(sv.loc[tt, "sigma__kf_dyn"].to_numpy() - np.sqrt(v0[cut])).max())
        else:
            r["saved_vs_recomputed_p_kf_dyn_maxabs"] = float(np.abs(sv.loc[tt, "p__kf_dyn"].to_numpy() - np.clip(m0[cut], 1e-6, 1 - 1e-6)).max())
        res[sp] = r; print(sp, r, flush=True)
    json.dump(res, open(OUT / "dyn_leak.json", "w"), indent=1)

def nfl():
    d, names = D.load("nfl"); n = len(names)
    arr = (d.a.to_numpy(), d.b.to_numpy(), d.y.to_numpy(), d.home.to_numpy(), d.season.to_numpy())
    est = d.split.isin(["train", "val"]).to_numpy()
    saved = json.loads((C.RES / "MATH-E27_fits.json").read_text())["B"]
    sd = saved["kf_dyn"]
    v = float(np.var(d.y[est]))
    free = ("q", "r", "hfa", "rho", "tau", "p0")
    best = None
    out = {}
    for lab, start in {"saved_theta_polish": {k: sd[k] for k in free}, "seasonal_start": {**{k: saved["kf_seasonal"][k] for k in free}, "q": 0.05},
                       "default": dict(q=v * 5e-4, r=v, tau=v * 0.02, p0=v * 0.1, rho=0.8, hfa=2.0)}.items():
        p, nll, _ = ss.fit_filter(*arr, n, kind="gaussian", est_mask=est, free=free, start=start, maxiter=500)
        out[lab] = {"nll": nll, "params": p.as_dict()}
        print(lab, round(nll, 2), {k: round(x, 4) for k, x in p.as_dict().items()}, flush=True)
    out["saved_nll"] = sd["nll"]
    # test CRPS of best refit vs saved
    bestk = min([k for k in out if isinstance(out[k], dict)], key=lambda k: out[k]["nll"])
    prm = ss.Params(**out[bestk]["params"])
    m, vv = ss.run_gaussian(*arr, n, prm)
    te = (d.split == "test").to_numpy()
    out["refit_best"] = bestk; out["refit_test_crps"] = float(crps_g(arr[2][te].astype(float), m[te], np.sqrt(vv[te])).mean())
    sv = pd.read_parquet(ROOT / "artifacts/predictions/MATH-E27.parquet"); sv = sv[sv.split == "test"]
    out["saved_test_crps_kf_dyn"] = float(crps_g(sv.y.to_numpy(float), sv.mu__kf_dyn.to_numpy(), sv.sigma__kf_dyn.to_numpy()).mean())
    out["saved_test_crps_elo"] = float(crps_g(sv.y.to_numpy(float), sv.mu__elo.to_numpy(), sv.sigma__elo.to_numpy()).mean())
    print(out["refit_best"], out["refit_test_crps"], out["saved_test_crps_kf_dyn"], out["saved_test_crps_elo"])
    json.dump(out, open(OUT / "nfl_refit.json", "w"), indent=1, default=float)

if __name__ == "__main__":
    {"rescore": rescore, "leak": leak, "nfl": nfl}[sys.argv[1]]()
