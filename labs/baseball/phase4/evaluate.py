"""Phase IV step 6: scoring of the simulator (pre-registered metrics).  Stages:
  select : validation scores of the (u, sigma_g) grid for S_only; writes config.json (frozen choice)
  val    : validation table for all four variants (sanity only)
  test   : THE test evaluation (refuses to run twice); saves MLB-E26..E29 and data/processed/mlb_p4/test_results.json
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from apex import PROCESSED, experiment, metrics as M
from labs.baseball.common import gameinfo
from labs.baseball.phase4 import run_sims as RS, teambase as TB
from labs.baseball.phase4.era90 import crps_pmf

OUT4 = PROCESSED / "mlb_p4"
KT = 20
VAR = ["full", "S_only", "L_only", "none"]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def gamedata(split):
    tab = RS.load_tab(split)
    gids = [str(x) for x in tab["gid"]]
    _, p22 = experiment.load("MLB-E22")
    p22 = p22.set_index("event_id").loc[gids]
    _, p24 = experiment.load("MLB-E24")
    p24 = p24.set_index("event_id")
    base = {}
    for m in ("negbin_no_announcement", "negbin_with_starter"):
        out = {}
        for side in ("a", "h"):
            pm = np.stack(p24.loc[[g + "-" + side for g in gids], f"pmf__{m}"].to_numpy()).astype(float)
            pm = np.hstack([pm[:, :KT - 1], pm[:, KT - 1:].sum(1, keepdims=True)])
            out[side] = pm / pm.sum(1, keepdims=True)
        base[m] = out
    gi = gameinfo().set_index("gid").loc[gids]
    ya = np.minimum(gi.vruns.to_numpy().astype(int), KT - 1)
    yh = np.minimum(gi.hruns.to_numpy().astype(int), KT - 1)
    pl = pd.read_parquet(OUT4 / "plays.parquet", columns=["gid", "inning", "top_bot", "runs"])
    pl = pl[pl.gid.isin(gids)]
    mx = pl.groupby("gid").inning.max().reindex(gids)
    rb = pl.groupby(["gid", "inning", "top_bot"]).runs.sum().reset_index()
    return {"tab": tab, "gids": gids, "p22": p22, "base": base, "ya": ya, "yh": yh, "extra": (mx.to_numpy() > 9).astype(float),
            "date": pd.to_datetime(p22.event_time).dt.strftime("%Y-%m-%d").to_numpy(), "season": p22.season.to_numpy(), "rb": rb, "yw": p22.y.to_numpy()}


def sim_load(split, name, N, u, s):
    z = np.load(OUT4 / f"sim_{split}_{name}_N{N}_u{u}_s{s}.npz")
    J = z["joint"] / N
    return {"J": J, "pa": J.sum(2), "ph": J.sum(1), "win": np.clip(z["home_win"], 0.005, 0.995), "extra": z["extra"], "rb": z["rb"],
            "played": z["played"], "npa": z["npa"], "N": N}


def tot_mar(J):
    G = J.shape[0]
    tot, mar = np.zeros((G, 2 * KT - 1)), np.zeros((G, 2 * KT - 1))
    for a in range(KT):
        tot[:, a:a + KT] += J[:, a, :]
        mar[:, KT - 1 - a:2 * KT - 1 - a] += J[:, a, :]
    return tot, mar


def base_J(b):
    return b["a"][:, :, None] * b["h"][:, None, :]


def scores(gd, J):
    tot, mar = tot_mar(J)
    yt, ym = gd["ya"] + gd["yh"], gd["yh"] - gd["ya"] + KT - 1
    return {"tot": crps_pmf(tot, yt), "mar": crps_pmf(mar, ym), "tot_pmf": tot, "mar_pmf": mar}


def ll(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot(d, gd):
    a = M.paired_bootstrap(d, gd["date"], n_boot=2000)
    b = M.paired_bootstrap(d, np.arange(len(d)).astype(str), n_boot=2000)
    w = a if (a["ci95"][1] - a["ci95"][0]) >= (b["ci95"][1] - b["ci95"][0]) else b
    return {"mean": w["mean"], "ci95": w["ci95"], "p": w["p"], "date_ci": a["ci95"], "game_ci": b["ci95"], "n": w["n"]}


def select():
    gd = gamedata("val")
    rows = []
    for u, s in RS.SELECT_GRID:
        r = sim_load("val", "S_only", RS.N_SELECT, u, s)
        sc = scores(gd, r["J"])
        rows.append({"u": u, "sigma_g": s, "total_crps": float(sc["tot"].mean()), "margin_crps": float(sc["mar"].mean()),
                     "win_ll": float(ll(gd["yw"], r["win"]).mean()), "extra_mean": float(r["extra"].mean())})
        rows[-1]["crit"] = (rows[-1]["total_crps"] + rows[-1]["margin_crps"]) / 2
        print(rows[-1], flush=True)
    for nm in ("negbin_no_announcement", "negbin_with_starter"):
        sc = scores(gd, base_J(gd["base"][nm]))
        print(nm, "total", sc["tot"].mean(), "margin", sc["mar"].mean())
    best = min(rows, key=lambda r: (round(r["crit"], 4), r["u"] + r["sigma_g"]))
    cfg = {"u": best["u"], "sigma_g": best["sigma_g"], "n_select": RS.N_SELECT, "grid": rows, "criterion": "mean(total CRPS, margin CRPS) on validation, S_only",
           "n_variants_tried": len(rows)}
    json.dump(cfg, open(OUT4 / "config.json", "w"), indent=1)
    print("chosen", best)


def val_table():
    cfg = json.load(open(OUT4 / "config.json"))
    gd = gamedata("val")
    for v in VAR:
        r = sim_load("val", v, RS.N_VAL, cfg["u"], cfg["sigma_g"])
        sc = scores(gd, r["J"])
        print(v, "win ll", ll(gd["yw"], r["win"]).mean(), "tot", sc["tot"].mean(), "mar", sc["mar"].mean())
    for m in ("no_announcement", "with_starter", "elo"):
        print(m, ll(gd["yw"], gd["p22"][f"p__{m}"].to_numpy()).mean())


def inning_cal(gd, r):
    """pooled predicted vs observed runs-per-half-inning pmf (regulation innings by number/half; extras pooled)."""
    gids = gd["gids"]
    G = len(gids)
    obs = np.zeros((10, 2, 6))
    nobs = np.zeros((10, 2))
    rb = gd["rb"].copy()
    rb["i"] = np.minimum(rb.inning, 10) - 1
    gi = pd.Series(np.arange(G), index=gids)
    for (i, h), d in rb.groupby(["i", "top_bot"]):
        k = np.minimum(d.runs.to_numpy(), 5).astype(int)
        np.add.at(obs[i, h], k, 1)
        nobs[i, h] += len(d)
    pred = np.zeros((10, 2, 6))
    npred = np.zeros((10, 2))
    for i in range(9):
        pred[i] = r["rb"][:, i].sum(0)
        npred[i] = r["played"][:, i].sum(0)
    pred[9] = r["rb"][:, 9:].sum((0, 1))[None].repeat(2, 0)[:, :] if False else 0
    for h in (0, 1):
        pred[9, h] = r["rb"][:, 9:, h].sum((0, 1))
        npred[9, h] = r["played"][:, 9:, h].sum(0).sum()
    po = pred / np.maximum(npred[..., None], 1)
    oo = obs / np.maximum(nobs[..., None], 1)
    tvd = 0.5 * np.abs(po - oo).sum(-1)
    return {"tvd_by_inning_half": tvd.round(4).tolist(), "tvd_mean_regulation": float(tvd[:9].mean()), "pred_mean_runs": (po * np.arange(6)).sum(-1).round(4).tolist(),
            "obs_mean_runs": (oo * np.arange(6)).sum(-1).round(4).tolist(), "pred_p0": po[..., 0].round(4).tolist(), "obs_p0": oo[..., 0].round(4).tolist()}


def test():
    f = OUT4 / "test_results.json"
    assert not f.exists(), "test already evaluated once (PROTOCOL_PHASE4 / HOLDOUT: one look)"
    cfg = json.load(open(OUT4 / "config.json"))
    u, s = cfg["u"], cfg["sigma_g"]
    gd, gv = gamedata("test"), gamedata("val")
    G = len(gd["gids"])
    y = gd["yw"]
    S = {v: sim_load("test", v, RS.N_TEST[v], u, s) for v in VAR}
    SV = {v: sim_load("val", v, RS.N_VAL, u, s) for v in VAR}
    res = {"n_test": G, "config": cfg, "mc_noise_floor": {v: 1 / (2 * S[v]["N"]) for v in VAR}}
    # ---- team baselines
    hist = TB.history().set_index("gid")
    tuned, ntried = TB.tune(hist.loc[gv["gids"]].reset_index(), np.ones(len(gv["gids"]), bool))
    P = {"elo": gd["p22"].p__elo.to_numpy(), "no_announcement": gd["p22"].p__no_announcement.to_numpy(),
         "with_starter": gd["p22"].p__with_starter.to_numpy()}
    PV = {k: gv["p22"][f"p__{k}"].to_numpy() for k in P}
    for nm in ("log5", "pythag"):
        pr = tuned[nm]["params"]
        P[nm] = TB.predict(hist.loc[gd["gids"]].reset_index(), pr["k"], pr["pw"], pr["x"], pr["hfa"], tuned[nm]["pyth"])
    for v in VAR:
        P["sim_" + v] = S[v]["win"]
        PV["sim_" + v] = SV[v]["win"]
    # stack on validation, applied to test
    st = LogisticRegression(C=1e4).fit(np.column_stack([logit(PV["sim_S_only"]), logit(PV["with_starter"])]), gv["yw"])
    P["stack_S_only_with_starter"] = st.predict_proba(np.column_stack([logit(P["sim_S_only"]), logit(P["with_starter"])]))[:, 1]
    res["stack_coef"] = {"coef": st.coef_.tolist(), "intercept": st.intercept_.tolist()}
    res["win_ll"] = {k: float(ll(y, p).mean()) for k, p in P.items()}
    res["win_ll_mc_corrected"] = {k: float(ll(y, p).mean() - (1 / (2 * S[k[4:]]["N"]) if k.startswith("sim_") else 0)) for k, p in P.items()}
    res["tuned_team"] = {"params": tuned, "n_variants": ntried}
    cmp = {}

    def add(name, d, minimum):
        b = boot(d, gd)
        b["minimum"] = minimum
        cmp[name] = b

    add("P1 S_only - with_starter (win ll)", ll(y, P["sim_S_only"]) - ll(y, P["with_starter"]), -0.002)
    add("P2 none - no_announcement (win ll)", ll(y, P["sim_none"]) - ll(y, P["no_announcement"]), -0.002)
    add("P6 full - none (win ll, information value)", ll(y, P["sim_full"]) - ll(y, P["sim_none"]), -0.002)
    for a, b_ in (("sim_S_only", "log5"), ("sim_S_only", "pythag"), ("sim_S_only", "elo"), ("sim_none", "log5"), ("sim_none", "pythag"),
                  ("sim_none", "elo"), ("sim_S_only", "sim_none"), ("sim_full", "sim_S_only"), ("sim_L_only", "sim_none"), ("sim_full", "sim_L_only"),
                  ("stack_S_only_with_starter", "with_starter"), ("with_starter", "no_announcement"), ("with_starter", "elo"), ("with_starter", "log5")):
        add(f"sec win ll {a} - {b_}", ll(y, P[a]) - ll(y, P[b_]), None)
    # ---- runs: baseline = independent negbin convolution
    JB = {m: base_J(gd["base"][m]) for m in gd["base"]}
    SC = {v: scores(gd, S[v]["J"]) for v in VAR}
    SB = {m: scores(gd, JB[m]) for m in JB}
    res["total_crps"] = {**{"sim_" + v: float(SC[v]["tot"].mean()) for v in VAR}, **{m: float(SB[m]["tot"].mean()) for m in SB}}
    res["margin_crps"] = {**{"sim_" + v: float(SC[v]["mar"].mean()) for v in VAR}, **{m: float(SB[m]["mar"].mean()) for m in SB}}
    nbw, nbn = "negbin_with_starter", "negbin_no_announcement"
    add("P3 S_only - nb_with_starter (total CRPS)", SC["S_only"]["tot"] - SB[nbw]["tot"], -0.02)
    add("P4 S_only - nb_with_starter (margin CRPS)", SC["S_only"]["mar"] - SB[nbw]["mar"], -0.02)
    add("sec none - nb_no_announcement (total CRPS)", SC["none"]["tot"] - SB[nbn]["tot"], None)
    add("sec none - nb_no_announcement (margin CRPS)", SC["none"]["mar"] - SB[nbn]["mar"], None)
    for a, b_ in (("S_only", "none"), ("full", "S_only"), ("L_only", "none"), ("full", "none")):
        add(f"info total CRPS {a} - {b_}", SC[a]["tot"] - SC[b_]["tot"], None)
        add(f"info margin CRPS {a} - {b_}", SC[a]["mar"] - SC[b_]["mar"], None)
    # ---- extra innings: 2-parameter recalibration on validation
    yex, yexv = gd["extra"], gv["extra"]
    tie = lambda g: (g["base"][nbw]["a"] * g["base"][nbw]["h"]).sum(1)
    pe = {}
    for nm, xv, xt in (("sim_S_only", SV["S_only"]["extra"], S["S_only"]["extra"]), ("nb_tie", tie(gv), tie(gd)),
                       ("sim_none", SV["none"]["extra"], S["none"]["extra"]), ("sim_full", SV["full"]["extra"], S["full"]["extra"])):
        lr = LogisticRegression(C=1e4).fit(logit(np.clip(xv, 1e-4, 1 - 1e-4))[:, None], yexv)
        pe[nm] = lr.predict_proba(logit(np.clip(xt, 1e-4, 1 - 1e-4))[:, None])[:, 1]
        pe[nm + "_raw"] = np.clip(xt, 1e-4, 1 - 1e-4)
    res["extra_ll"] = {k: float(ll(yex, p).mean()) for k, p in pe.items()}
    res["extra_base_rate"] = float(yex.mean())
    add("P5 S_only - nb_tie (extra-innings ll, recalibrated)", ll(yex, pe["sim_S_only"]) - ll(yex, pe["nb_tie"]), -0.002)
    # ---- over/under thresholds and shutouts
    for thr in (7.5, 8.5, 9.5):
        k = int(np.floor(thr))
        ys = ((gd["ya"] + gd["yh"]) > thr).astype(float)
        ps = 1 - SC["S_only"]["tot_pmf"][:, :k + 1].sum(1)
        pbn = 1 - SB[nbw]["tot_pmf"][:, :k + 1].sum(1)
        add(f"sec P(total>{thr}) ll S_only - nb_with_starter", ll(ys, ps) - ll(ys, pbn), None)
    res["shutout"] = {"obs": [float((gd["ya"] == 0).mean()), float((gd["yh"] == 0).mean())],
                      "sim_S_only": [float(S["S_only"]["pa"][:, 0].mean()), float(S["S_only"]["ph"][:, 0].mean())],
                      "nb": [float(gd["base"][nbw]["a"][:, 0].mean()), float(gd["base"][nbw]["h"][:, 0].mean())]}
    res["extra_rate"] = {"obs": float(yex.mean()), "sim_S_only": float(S["S_only"]["extra"].mean()), "nb_tie": float(tie(gd).mean())}
    res["inning_calibration"] = inning_cal(gd, S["S_only"])
    res["npa_mean"] = {v: float(S[v]["npa"].mean()) for v in VAR}
    res["obs_total_mean"] = float((gd["ya"] + gd["yh"]).mean())
    res["sim_total_mean"] = {v: float((np.arange(2 * KT - 1) * SC[v]["tot_pmf"]).sum(1).mean()) for v in VAR}
    res["comparisons"] = cmp
    # Holm over the registered family P1..P5 (+ Q1-Q3 appended by the report; here m=5 partial and m=9 conservative)
    prim = [k for k in cmp if k[:2] in ("P1", "P2", "P3", "P4", "P5", "P6")]
    p = np.array([cmp[k]["p"] for k in prim])
    order = np.argsort(p)
    adj9 = np.empty(len(p))
    run = 0.0
    for r_, i in enumerate(order):
        run = max(run, (9 - r_) * p[i])
        adj9[i] = min(1, run)
    for k, a in zip(prim, adj9):
        cmp[k]["holm_p_m9_partial"] = float(a)
    json.dump(res, open(f, "w"), indent=1, default=float)
    save_experiments(gd, P, S, SC, SB, pe, y)
    print(json.dumps({k: res[k] for k in ("win_ll", "total_crps", "margin_crps", "extra_ll", "shutout", "extra_rate")}, indent=1, default=float))
    for k, v in cmp.items():
        print(k, round(v["mean"], 5), [round(x, 5) for x in v["ci95"]], v.get("holm_p_m9_partial"))


def status(c, minimum):
    if minimum is None:
        return "Inconclusive"
    if c["ci95"][1] < 0 and c["mean"] <= minimum:
        return "Preliminary"
    if c["ci95"][0] > 0 or c["ci95"][0] > minimum:
        return "Rejected"
    return "Inconclusive"


def save_experiments(gd, P, S, SC, SB, pe, y):
    res = json.load(open(OUT4 / "test_results.json"))
    cmp = res["comparisons"]
    ds = {"sources": ["Retrosheet", "Statcast", "Chadwick register", "MLB park dimensions"], "n_train": 0, "n_val": 0, "n_test": len(gd["gids"]),
          "train_period": "2016-2021 (PA model, transitions, exit hazards)", "val_period": "2022-2023 (choice of u, sigma_g; recalibration)",
          "test_period": "2024-2026 (SEEN)"}
    base = pd.DataFrame({"event_id": gd["gids"], "event_time": pd.to_datetime(gd["date"]), "season": gd["season"], "split": "test"})
    common = {"phase": 4, "agent": "apex-baseball", "sport": "mlb", "dataset": ds, "ablations": [],
              "selection_data": "validation 2022-2023 only; sim settings grid + recalibration", "n_variants_tried": 6 + 24 + 4,
              "weaknesses": "Test seasons seen. Actual starter (not announced probable) and actual lineup used for known cells. Simulator ignores substitutions, "
                            "individual bullpen usage, weather change during game. MC noise 1/(2N) in win log loss. Team baselines have no lineup information.",
              "next_action": "Independent audit; prospective evaluation 2027 only if audited.",
              "run_command": "uv run python -m labs.baseball.phase4.run_sims test; uv run python -m labs.baseball.phase4.evaluate test"}
    yw = y.astype(float)
    wm = {"sim_" + v: "event-level PA/half-inning/game simulator, " + v for v in VAR}
    wm.update({"log5": "tuned log5", "pythag": "tuned Pythagorean log5", "elo": "tuned Elo (E22)", "no_announcement": "Phase II logistic (E22)",
               "with_starter": "Phase II logistic with starter (E22)", "stack_S_only_with_starter": "2-parameter stack"})
    d = base.assign(y=yw)
    for k, p in P.items():
        d[f"p__{k}"] = np.clip(p, 1e-6, 1 - 1e-6)
    experiment.save({**common, "id": "MLB-E26", "title": "Home win: event-level simulator vs tuned log5/Pythagorean/Elo and Phase II models; information value of lineup and starter",
                     "hypothesis_ids": ["MLB-H26"], "task": "binary", "models": {k: {"description": v, "params": {}, "complexity": "high" if k.startswith("sim") else "low"} for k, v in wm.items()},
                     "baseline": "with_starter", "primary": "sim_S_only", "status": status(cmp["P1 S_only - with_starter (win ll)"], -0.002),
                     "interpretation": "P1 " + json.dumps(cmp["P1 S_only - with_starter (win ll)"], default=float)[:300]}, d)
    tot = base.assign(y=(gd["ya"] + gd["yh"]).astype(float))
    for v in VAR:
        tot[f"pmf__sim_{v}"] = list(SC[v]["tot_pmf"].astype("float32"))
    for m in SB:
        tot[f"pmf__{m}"] = list(SB[m]["tot_pmf"].astype("float32"))
    for c in [c for c in tot.columns if c.startswith("pmf__")]:
        a = np.stack(tot[c].to_numpy()).astype(np.float64)
        tot[c] = list((a / a.sum(1, keepdims=True)).astype("float32"))
    experiment.save({**common, "id": "MLB-E27", "title": "Game total runs distribution: simulator vs independent NegBin convolution",
                     "hypothesis_ids": ["MLB-H26"], "task": "count", "models": {c[5:]: {"description": c, "params": {}, "complexity": "medium"} for c in tot.columns if c.startswith("pmf__")},
                     "baseline": "negbin_with_starter", "primary": "sim_S_only", "status": status(cmp["P3 S_only - nb_with_starter (total CRPS)"], -0.02),
                     "interpretation": "Total runs, each team capped at 19."}, tot)
    mar = base.assign(y=(gd["yh"] - gd["ya"] + KT - 1).astype(float))
    for v in VAR:
        mar[f"pmf__sim_{v}"] = list(SC[v]["mar_pmf"].astype("float32"))
    for m in SB:
        mar[f"pmf__{m}"] = list(SB[m]["mar_pmf"].astype("float32"))
    for c in [c for c in mar.columns if c.startswith("pmf__")]:
        a = np.stack(mar[c].to_numpy()).astype(np.float64)
        mar[c] = list((a / a.sum(1, keepdims=True)).astype("float32"))
    experiment.save({**common, "id": "MLB-E28", "title": "Home-minus-away run margin distribution: simulator vs independent NegBin convolution",
                     "hypothesis_ids": ["MLB-H26"], "task": "count", "models": {c[5:]: {"description": c, "params": {}, "complexity": "medium"} for c in mar.columns if c.startswith("pmf__")},
                     "baseline": "negbin_with_starter", "primary": "sim_S_only", "status": status(cmp["P4 S_only - nb_with_starter (margin CRPS)"], -0.02),
                     "interpretation": "y = margin + 19 (support 0..38); CRPS is translation invariant."}, mar)
    ex = base.assign(y=gd["extra"])
    for k, p in pe.items():
        ex[f"p__{k}"] = p
    experiment.save({**common, "id": "MLB-E29", "title": "Game goes to extra innings: simulator vs tie probability of independent NegBin scores (recalibrated on validation)",
                     "hypothesis_ids": ["MLB-H26"], "task": "binary", "models": {k: {"description": k, "params": {}, "complexity": "medium"} for k in pe},
                     "baseline": "nb_tie", "primary": "sim_S_only", "status": status(cmp["P5 S_only - nb_tie (extra-innings ll, recalibrated)"], -0.002),
                     "interpretation": "Recalibration: 2-parameter logistic fitted on validation 2022-23."}, ex)


if __name__ == "__main__":
    {"select": select, "val": val_table, "test": test}[sys.argv[1]]()
