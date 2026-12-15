"""Audit MATH-E31 / E41-E44: own numerical Hessian of the type-II ML objective at the saved fit-B optimum (two step sizes),
marginal sd of log q, curvature/profile of q, and delta-method sd of the effective memory. Also per-sport weight carried across an offseason.
uv run python -m labs.audit.phase3_math.laplace_check nba nfl mlb atp wta"""
import json, sys, math
import numpy as np
from apex import ROOT
from labs.mathematics.phase3 import data as D, common3 as C
from labs.mathematics.phase3.lib import statespace as ss
EID = {"nba": "MATH-E26", "nfl": "MATH-E27", "mlb": "MATH-E28", "atp": "MATH-E29", "wta": "MATH-E30"}
res = {}
for sp in sys.argv[1:]:
    d, names = D.load(sp); kind, n = D.KIND[sp], len(names)
    f = json.loads((C.RES / f"{EID[sp]}_fits.json").read_text())["B"]["kf_dyn"]
    arr = (d.a.to_numpy(), d.b.to_numpy(), d.y.to_numpy(float), d.home.to_numpy(), d.season.to_numpy())
    est = d.split.isin(["train", "val"]).to_numpy()
    nm = ["q", "r", "hfa", "rho", "tau"] if kind == "gaussian" else ["q", "rho", "tau"]
    th0 = np.array([{"q": math.log(f["q"]), "r": math.log(f["r"]) if kind == "gaussian" else 0, "hfa": f["hfa"], "rho": math.log(f["rho"] / (1 - f["rho"])), "tau": math.log(f["tau"])}[k] for k in nm])
    def nll(th):
        v = dict(zip(nm, th))
        prm = ss.Params(q=math.exp(v["q"]), r=math.exp(v["r"]) if "r" in v else 1.0, hfa=v.get("hfa", f["hfa"]), rho=1 / (1 + math.exp(-v["rho"])), tau=math.exp(v["tau"]), p0=f["p0"])
        if kind == "gaussian":
            m, vv = ss.run_gaussian(*arr, n, prm); return ss.gaussian_nll(m[est], vv[est], arr[2][est])
        p, _, _ = ss.run_logistic(*arr, n, prm); pe = np.clip(p[est], 1e-9, 1 - 1e-9); y = arr[2][est]
        return float(-np.sum(y * np.log(pe) + (1 - y) * np.log(1 - pe)))
    out = {}
    for eps in (0.05, 0.2):
        cov, H = ss.laplace_hyper_posterior(nll, th0, eps=np.full(len(th0), eps))
        out[f"eps{eps}"] = {"sd_logq": float(math.sqrt(cov[0, 0])), "cond_sd_logq": float(1 / math.sqrt(H[0, 0])), "eigs": np.linalg.eigvalsh(H).tolist()}
    # profile (others fixed) of log q: delta nll at +-1 and 2 lab sd
    f0 = nll(th0); prof = {}
    for k in (-0.6, -0.3, 0.3, 0.6):
        t = th0.copy(); t[0] += k; prof[str(k)] = nll(t) - f0
    out["profile_fixed_others_dNLL"] = prof
    # offseason carry weight and memory
    q, r = f["q"], f["r"] if kind == "gaussian" else 4.0
    P = (-q + math.sqrt(q * q + 4 * q * r)) / 2; K = (P + q) / (P + q + r)
    G = float(__import__("pandas").DataFrame({"t": np.r_[arr[0], arr[1]], "s": np.r_[arr[4], arr[4]]}).groupby(["t", "s"]).size().loc[lambda x: x >= 5].mean())
    out["K"], out["G"] = K, G
    out["weight_on_previous_seasons"] = (1 - K) ** G * f["rho"]
    out["memory_seasons_within"] = (2 - K) / K / G
    out["delta_sd_log_memory_approx_half_sd_logq"] = 0.5 * out["eps0.05"]["sd_logq"]
    res[sp] = out
    print(sp, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items() if k not in ("eps0.05", "eps0.2")}, "sd logq", round(out["eps0.05"]["sd_logq"], 4), round(out["eps0.2"]["sd_logq"], 4), "lab", round(json.loads((C.RES / f"{EID[sp]}_paramunc.json").read_text())["theta_sd"]["q"], 4), flush=True)
    json.dump(res, open(ROOT / f"labs/audit/phase3_math/laplace_check_{'_'.join(sys.argv[1:])}.json", "w"), indent=1)
