"""MATH-E41..E44: does integrating hyperparameter uncertainty change forecast calibration vs plug-in?

uv run python -m labs.mathematics.phase3.exp_paramunc nba|nfl|mlb|atp|wta
Posterior over unconstrained hyperparameters theta=(log q, log r, hfa, logit rho, log tau) [tennis: (log q, logit rho,
log tau)] is the Laplace approximation N(theta_hat, H^-1), H = numerical Hessian of the negative log marginal likelihood
(train+val window), flat prior; p0 fixed at its estimate. S=24 draws; the filter is rerun from the start for every draw.
Predictive = equal-weight Gaussian mixture (margins; exact mixture CRPS) or mean probability (tennis). Latent-state
uncertainty is already inside the filter's predictive variance in BOTH arms; only hyperparameter uncertainty differs.
"""
import math
import sys

import numpy as np
import pandas as pd

from apex import metrics as M
from labs.mathematics.phase3 import common3 as C, data as D
from labs.mathematics.phase3.exp_dynamic import EID as DEID, MIN
from labs.mathematics.phase3.lib import mc, statespace as ss

EID = {"nba": "MATH-E41", "nfl": "MATH-E42", "mlb": "MATH-E43", "atp": "MATH-E44", "wta": None}
S = 24


def main(sport):
    d, names = D.load(sport)
    kind, n = D.KIND[sport], len(names)

    import json
    fits = json.loads((C.RES / f"{DEID[sport]}_fits.json").read_text())["B"]["kf_dyn"]
    arr = (d.a.to_numpy(), d.b.to_numpy(), d.y.to_numpy(float), d.home.to_numpy(), d.season.to_numpy())
    est = d.split.isin(["train", "val"]).to_numpy()
    names_p = ["q", "r", "hfa", "rho", "tau"] if kind == "gaussian" else ["q", "rho", "tau"]
    p0, hfa0 = fits["p0"], fits["hfa"]

    def th_of(f):
        ex = {"q": math.log(max(f["q"], 1e-8)), "r": math.log(f.get("r", 1.0)), "hfa": f["hfa"],
              "rho": math.log(f["rho"] / (1 - f["rho"])), "tau": math.log(max(f["tau"], 1e-8))}
        return np.array([ex[k] for k in names_p])

    def prm_of(th):
        v = dict(zip(names_p, th))
        return ss.Params(q=math.exp(min(v["q"], 12)), r=math.exp(v["r"]) if "r" in v else 1.0, hfa=v.get("hfa", hfa0),
                         rho=1 / (1 + math.exp(-v["rho"])), tau=math.exp(min(v["tau"], 12)), p0=p0)

    def run(th):
        prm = prm_of(th)
        if kind == "gaussian":
            m, v = ss.run_gaussian(*arr, n, prm)
            return m, v
        p, _, _ = ss.run_logistic(*arr, n, prm)
        return p, None

    def nll(th):
        a, b = run(th)
        if kind == "gaussian":
            return ss.gaussian_nll(a[est], b[est], arr[2][est])
        pe = np.clip(a[est], 1e-9, 1 - 1e-9)
        y = arr[2][est]
        return float(-np.sum(y * np.log(pe) + (1 - y) * np.log(1 - pe)))

    th_hat = th_of(fits)
    cov, H = ss.laplace_hyper_posterior(nll, th_hat, eps=np.full(len(th_hat), 0.1))
    rng = np.random.default_rng(M.SEED if hasattr(M, "SEED") else 20261213)
    draws = rng.multivariate_normal(th_hat, cov, S)
    sd = np.sqrt(np.diag(cov))
    runs = [run(t) for t in draws]
    plug = run(th_hat)
    te = (d.split == "test").to_numpy()
    va = (d.split == "val").to_numpy()
    out = {"sport": sport, "theta_hat": dict(zip(names_p, th_hat)), "theta_sd": dict(zip(names_p, sd)), "S": S,
           "hessian_eigs": np.linalg.eigvalsh(H)}
    y = arr[2]
    if kind == "gaussian":
        MU = np.stack([r[0] for r in runs], 1)
        VAR = np.stack([r[1] for r in runs], 1)
        l_plug = M.crps_gaussian_each(y[te], plug[0][te], np.sqrt(plug[1][te]))
        l_mix = mc.gaussian_mixture_crps(y[te], MU[te], VAR[te])
        mm, vv = mc.gaussian_mixture_moments(MU, VAR)
        pit = lambda z: z
        mix_cdf = mc.gaussian_mixture_cdf(y[te], MU[te], VAR[te])
        plug_cdf = M.crps_gaussian_each  # placeholder to keep namespace tidy
        from scipy.stats import norm
        cov80 = lambda cdf: float(np.mean((cdf > 0.1) & (cdf < 0.9)))
        out["coverage80"] = {"plug": cov80(norm.cdf((y[te] - plug[0][te]) / np.sqrt(plug[1][te]))), "mix": cov80(mix_cdf)}
        out["sigma_ratio_mix_over_plug_mean"] = float(np.mean(np.sqrt(vv[te]) / np.sqrt(plug[1][te])))
        out["win_ll"] = {}
        nz = te & (y != 0)
        yy = (y[nz] > 0).astype(float)
        pl = norm.cdf(plug[0][nz] / np.sqrt(plug[1][nz]))
        pm = np.mean(norm.cdf(MU[nz] / np.sqrt(VAR[nz])), axis=1)
        out["win_ll"] = {"plug": M.log_loss(yy, pl.clip(1e-6, 1 - 1e-6)), "mix": M.log_loss(yy, pm.clip(1e-6, 1 - 1e-6))}
        mn = 0.002 * float(l_plug.mean())
    else:
        P = np.stack([r[0] for r in runs], 1)
        pm = P.mean(axis=1)
        l_plug = M.log_loss_each(y[te], plug[0][te].clip(1e-6, 1 - 1e-6))
        l_mix = M.log_loss_each(y[te], pm[te].clip(1e-6, 1 - 1e-6))
        mn = 0.0005
    tt = d[te]
    cmp = C.compare(l_mix, l_plug, C.day_of(tt.t), mn)
    out["test"] = {"plug": float(l_plug.mean()), "mix": float(l_mix.mean()), "diff": cmp}
    C.jdump(out, C.RES / f"{DEID[sport]}_paramunc.json")
    print(sport, out["theta_sd"], out["test"]["plug"], out["test"]["mix"], cmp["mean"], cmp["ci95"], cmp["status"])
    if EID[sport]:
        rows = pd.DataFrame({"event_id": tt.event_id.to_numpy(), "event_time": tt.t.to_numpy(), "season": tt.season.to_numpy(),
                             "split": "test", "y": y[te]})
        if kind == "gaussian":
            rows["mu__plug"], rows["sigma__plug"] = plug[0][te], np.sqrt(plug[1][te])
            rows["mu__mix"], rows["sigma__mix"] = mm[te], np.sqrt(vv[te])
        else:
            rows["p__plug"], rows["p__mix"] = plug[0][te].clip(1e-6, 1 - 1e-6), pm[te].clip(1e-6, 1 - 1e-6)
        meta = {"id": EID[sport], "sport": "tennis" if kind == "logistic" else sport,
                "title": f"Hyperparameter-uncertainty propagation vs plug-in: {sport}",
                "hypothesis_ids": ["MATH-H16"], "task": "continuous" if kind == "gaussian" else "binary",
                "dataset": {"sources": ["see labs.mathematics.phase3.data"], "n_train": int((d.split == 'train').sum()), "n_val": int(va.sum()),
                            "n_test": int(te.sum()), "train_period": "train+val estimation window", "val_period": "see E26-E30",
                            "test_period": "see E26-E30 (previously examined seasons)"},
                "models": {"plug": {"description": "filter at the ML hyperparameters", "params": fits, "complexity": "medium"},
                           "mix": {"description": f"{S}-draw Laplace posterior mixture over hyperparameters", "params": {}, "complexity": "medium"}},
                "baseline": "plug", "primary": "mix", "status": cmp["status"], "n_variants_tried": 1,
                "selection_data": "none (frozen E26-E30 fit)", "min_effect": mn,
                "interpretation": (f"Test loss mix minus plug {cmp['mean']:+.5f} [{cmp['ci95'][0]:+.5f}, {cmp['ci95'][1]:+.5f}]; "
                                   f"means plug {out['test']['plug']:.4f} mix {out['test']['mix']:.4f}; theta sd {out['theta_sd']}. "
                                   "Stored mu/sigma of the mixture are moment-matched Gaussians; the headline uses the exact mixture CRPS."),
                "weaknesses": "Laplace approximation on transformed scale, flat prior, p0 fixed; stored sigma is moment matched (score from file differs slightly from exact mixture CRPS); test seasons previously examined.",
                "next_action": "None; state uncertainty already captured by the filter.",
                "run_command": f"uv run python -m labs.mathematics.phase3.exp_paramunc {sport}"}
        C.save_experiment(meta, rows.assign(event_time=pd.to_datetime(rows.event_time, utc=True)))


if __name__ == "__main__":
    main(sys.argv[1])
