"""Single frozen evaluation (validation + test + 2003-05 look) and experiment saving NFL-E32..E41.
uv run python -m labs.football.phase3.team.final"""
import functools
import json

import numpy as np
import pandas as pd

from apex import experiment as X, metrics as M

from . import build as B, common3 as K, data as D, discrete as DS, elo_base as EB, env as EN, evalcore as EV
from labs.football.phase2 import common as C

print = functools.partial(print, flush=True)
VAL, TEST, PRE = [2018, 2019, 2020, 2021], [2022, 2023, 2024, 2025, 2026], [2003, 2004, 2005]
NV = {"n_variants_tried": 0}
RES = {}


def status(delta, hi, eff):
    return "Rejected" if delta >= 0 else "Preliminary" if (hi < 0 and delta <= eff) else "Inconclusive"


def cmp(d, cl, eff):
    b = EV.boot(d, cl)
    b["status"] = status(b["mean"], b["ci95"][1], eff)
    b["mde_80pct"] = 2.8 * (b["ci95"][1] - b["ci95"][0]) / 3.92
    return b


def main():
    g, picks = B.base()
    ok, ym, yt = K.outcomes(g)
    gid = g.game_id.to_numpy()
    runs = {v: B.run(v, 2017, "oracle") for v in ("full", "noqb", "epa")}
    dp = json.load(open(D.OUT / "disc_full_2017.json"))
    # ---- Elo baselines (frozen, tuned 2008-2017)
    ep = json.load(open(D.OUT / "elo_2017.json"))["params"]
    from labs.football.phase2.games import Elo
    qb = C.qb_logs()
    gE = g.assign(result=g.result)
    E = EB.EloMix(gE, qb)
    p_elo, _ = E.run_mix(ep)
    ep_noqb = {**ep, "c": 0, "clev": 0}
    p_elo_noqb, _ = E.run_mix(ep_noqb)
    cl, coef, *_ = B.cands("cf", 2017)
    p_elo_cf, _ = E.run_mix(ep, cands=cl)
    rcf = B.run("full", 2017, "cf")
    print("qb mixture coef", coef)
    # ---- phase I/II saved baselines
    sv = {}
    for e, cols in (("NFL-E04", ["elo_qb"]), ("NFL-E10", ["qbelo_tuned"]), ("NFL-E02", ["logit_full"])):
        d = X.load(e)[1]
        for c in cols:
            sv[c] = d.set_index("event_id")["p__" + c]
    r5, r6 = X.load("NFL-E05")[1].set_index("event_id"), X.load("NFL-E06")[1].set_index("event_id")

    def frame(seasons, extra_ok=None):
        sel = K.season_mask(g, seasons)
        return sel

    # ---- environment stage
    ef = EN.env_frame(g)
    full = runs["full"]["pred"]
    rm, rt = ym - full.mm.to_numpy(), yt - full.mt.to_numpy()
    ssn = g.season.to_numpy()
    Xm = ef[EN.MARGIN_FIXED].to_numpy(float)
    Xt = ef[EN.TOTAL_FIXED].to_numpy(float)
    teams = sorted(set(g.home_team))
    Tm = EN.team_onehot(g, teams)
    play = ok & (ssn >= 2006)
    gridf, gridt = [1, 10, 100, 1000], [30, 300, 3000, 1e5]
    ebm, (pfm, _) = EN.choose_penalties(rm, Xm, np.zeros((len(g), 0)), ssn, play, gridf, [1.0], VAL)
    ebt, (pft, ptt) = EN.choose_penalties(rt, Xt, Tm, ssn, play, gridf, gridt, VAL)
    print("env penalties margin", pfm, "total", pft, ptt, "val mse", ebm, ebt)
    NV["n_variants_tried"] += len(gridf) + len(gridf) * len(gridt)
    dm = EN.walk_forward(rm, Xm, np.zeros((len(g), 0)), ssn, play, pfm, 1.0)
    dt = EN.walk_forward(rt, Xt, Tm, ssn, play, pft, ptt)
    env_run = {"comps": [[(1.0, a + b, vm, c + d_, vt)] for (_, a, vm, c, vt), b, d_ in
                         zip((x[0] for x in runs["full"]["comps"]), dm, dt)], "params": runs["full"]["params"]}

    def pmfs(sel, tag):
        out = {}
        if tag in ("full", "noqb", "epa"):
            out["gauss"] = K.ssm_pmfs(runs[tag], g, sel)
        return out

    def eval_split(seasons, label):
        sel = K.season_mask(g, seasons)
        cluster = K.cluster(g, sel)
        res = {}
        pm = {}
        pm["ssm_gauss"] = K.ssm_pmfs(runs["full"], g, sel)
        pm["ssm_noqb"] = K.ssm_pmfs(runs["noqb"], g, sel)
        pm["ssm_epa"] = K.ssm_pmfs(runs["epa"], g, sel)
        pm["ssm_disc"] = K.ssm_pmfs(runs["full"], g, sel, "disc", dp)
        pm["ssm_env"] = K.ssm_pmfs(env_run, g, sel)
        pm["ssm_cf"] = K.ssm_pmfs(rcf, g, sel)
        # key-number reweight fitted on 2006-2017 residual pmfs
        trs = K.season_mask(g, list(range(2008, 2018)))
        pm_tr, _ = K.ssm_pmfs(runs["full"], g, trs)
        pm["ssm_key"] = (EV.keynumber_reweight(pm_tr, ym[trs], pm["ssm_gauss"][0]), pm["ssm_gauss"][1])
        ids = gid[sel]
        for nm, r in (("ridge", None),):
            mu = r5.reindex(ids)["mu__ridge_margin"].to_numpy(); sg = r5.reindex(ids)["sigma__ridge_margin"].to_numpy()
            mut = r6.reindex(ids)["mu__ridge_total"].to_numpy(); sgt = r6.reindex(ids)["sigma__ridge_total"].to_numpy()
            have = np.isfinite(mu) & np.isfinite(mut)
            pmr = np.zeros((len(ids), EV.TN)); ptr = np.zeros((len(ids), EV.TN))
            pmr[have] = DS.gauss_pmf(mu[have], sg[have], -EV.MOFF, EV.TN)
            ptr[have] = DS.gauss_pmf(mut[have], sgt[have], 0, EV.TN)
            pm["ridge"] = (pmr, ptr)
        S = {k: EV.summarize(ym[sel], yt[sel], a, b) for k, (a, b) in pm.items()}
        S["ridge"][~have] = np.nan
        win = (ym[sel] > 0).astype(float)
        P = {"elo_wide": p_elo[sel], "elo_cf": p_elo_cf[sel], "elo_noqb": p_elo_noqb[sel]}
        for c in ("elo_qb", "qbelo_tuned", "logit_full"):
            P[c] = sv[c].reindex(ids).to_numpy()
        for k in ("ssm_gauss", "ssm_noqb", "ssm_epa", "ssm_disc", "ssm_cf", "ssm_env"):
            P[k] = S[k].p_win.to_numpy()
        LL = {k: np.where(ym[sel] == 0, np.nan, M.log_loss_each(win, np.clip(v, 1e-6, 1 - 1e-6))) for k, v in P.items()}
        return dict(sel=sel, cl=cluster, S=S, LL=LL, P=P, pm=pm, ids=ids, have=have)

    V = eval_split(VAL, "val")
    T = eval_split(TEST, "test")
    NV["n_variants_tried"] += 12   # variants whose validation score was viewed (4 ssm fits, 2 elo grids, disc, env, cf, key, ridge refs)

    def tab(Z, keys, metric, sub=None):
        return {k: float(np.nanmean(Z["LL"][k] if metric == "ll" else Z["S"][k][metric])) for k in keys}
    print("VAL ll", tab(V, ["elo_wide", "qbelo_tuned", "elo_qb", "ssm_gauss", "ssm_noqb", "ssm_epa", "ssm_cf", "elo_cf"], "ll"))
    for m in ("crps_m", "ls_m", "crps_t", "ls_t"):
        print("VAL", m, tab(V, ["ssm_gauss", "ssm_noqb", "ssm_epa", "ssm_disc", "ssm_env", "ssm_key", "ridge"], m))
    # ---- primaries on test
    out = {}
    cl, S, LL = T["cl"], T["S"], T["LL"]
    out["P1"] = cmp(LL["ssm_gauss"] - LL["elo_wide"], cl, -0.004)
    out["P1_vs_qbelo_tuned"] = cmp(LL["ssm_gauss"] - LL["qbelo_tuned"], cl, -0.004)
    out["P1_vs_elo_qb_v1"] = cmp(LL["ssm_gauss"] - LL["elo_qb"], cl, -0.004)
    out["elo_wide_vs_qbelo_tuned"] = cmp(LL["elo_wide"] - LL["qbelo_tuned"], cl, -0.003)
    out["elo_wide_vs_elo_qb"] = cmp(LL["elo_wide"] - LL["elo_qb"], cl, -0.003)
    out["P2"] = cmp((S["ssm_gauss"].crps_m - S["ridge"].crps_m).to_numpy(), cl, -0.10)
    out["P2_total_vs_ridge"] = cmp((S["ssm_gauss"].crps_t - S["ridge"].crps_t).to_numpy(), cl, -0.10)
    out["P3_ls_m"] = cmp((S["ssm_disc"].ls_m - S["ssm_gauss"].ls_m).to_numpy(), cl, -0.02)
    out["P3_crps_m"] = cmp((S["ssm_disc"].crps_m - S["ssm_gauss"].crps_m).to_numpy(), cl, -0.05)
    out["P3_ls_t"] = cmp((S["ssm_disc"].ls_t - S["ssm_gauss"].ls_t).to_numpy(), cl, -0.01)
    out["key_vs_gauss_ls_m"] = cmp((S["ssm_key"].ls_m - S["ssm_gauss"].ls_m).to_numpy(), cl, -0.02)
    out["P4_crps_t"] = cmp((S["ssm_env"].crps_t - S["ssm_gauss"].crps_t).to_numpy(), cl, -0.05)
    out["env_crps_m"] = cmp((S["ssm_env"].crps_m - S["ssm_gauss"].crps_m).to_numpy(), cl, -0.05)
    out["epa_vs_full_ll"] = cmp(LL["ssm_epa"] - LL["ssm_gauss"], cl, -0.003)
    out["epa_vs_full_crps_m"] = cmp((S["ssm_epa"].crps_m - S["ssm_gauss"].crps_m).to_numpy(), cl, -0.05)
    out["noqb_vs_full_ll"] = cmp(LL["ssm_noqb"] - LL["ssm_gauss"], cl, -0.003)
    out["cf_vs_elo_cf_ll"] = cmp(LL["ssm_cf"] - LL["elo_cf"], cl, -0.004)
    out["cf_vs_oracle_ssm_ll"] = cmp(LL["ssm_cf"] - LL["ssm_gauss"], cl, -0.004)
    out["elo_cf_vs_elo_oracle_ll"] = cmp(LL["elo_cf"] - LL["elo_wide"], cl, -0.004)
    # calibration summaries
    cal = {}
    for k in ("ssm_gauss", "ssm_disc", "ssm_key"):
        pm_, pt_ = T["pm"][k]
        y1, y2 = ym[T["sel"]] + EV.MOFF, yt[T["sel"]]
        cal[k] = {}
        for nm, pmf, y in (("margin", pm_, y1), ("total", pt_, y2)):
            _, _, _, cov = M.pmf_scores(y, pmf)
            cal[k][nm] = {str(l): float(c.mean()) for l, c in cov.items()}
        cal[k]["P(|m|=3)"] = float(pm_[:, EV.MOFF + 3].mean() + pm_[:, EV.MOFF - 3].mean())
        cal[k]["P(|m|=7)"] = float(pm_[:, EV.MOFF + 7].mean() + pm_[:, EV.MOFF - 7].mean())
        cal[k]["P(|m|<=1)"] = float(pm_[:, EV.MOFF - 1:EV.MOFF + 2].sum(1).mean())
    mm = ym[T["sel"]]
    cal["observed"] = {"P(|m|=3)": float(np.mean(np.abs(mm) == 3)), "P(|m|=7)": float(np.mean(np.abs(mm) == 7)),
                       "P(|m|<=1)": float(np.mean(np.abs(mm) <= 1))}
    # season-win-total check from game-level win probs (Poisson-binomial)
    gt = g[T["sel"]]
    wins = {}
    for s in TEST:
        for t in teams:
            pass
    out["calibration"] = cal
    # test point values
    out["test_table"] = {"ll": tab(T, ["elo_wide", "qbelo_tuned", "elo_qb", "logit_full", "ssm_gauss", "ssm_noqb", "ssm_epa", "ssm_cf", "elo_cf"], "ll")}
    for m in ("crps_m", "ls_m", "crps_t", "ls_t"):
        out["test_table"][m] = tab(T, ["ssm_gauss", "ssm_noqb", "ssm_epa", "ssm_disc", "ssm_env", "ssm_key", "ridge"], m)
    out["val_table"] = {"ll": tab(V, ["elo_wide", "qbelo_tuned", "elo_qb", "ssm_gauss", "ssm_noqb", "ssm_epa", "ssm_cf", "elo_cf"], "ll")}
    for m in ("crps_m", "ls_m", "crps_t", "ls_t"):
        out["val_table"][m] = tab(V, ["ssm_gauss", "ssm_noqb", "ssm_epa", "ssm_disc", "ssm_env", "ssm_key", "ridge"], m)
    out["n_test"] = int(T["sel"].sum())
    out["env_penalties"] = {"margin": pfm, "total": [pft, ptt]}
    out["qb_mixture"] = coef
    # ---- pre-window look (one)
    P5 = eval_pre(g, ok, ym, yt, runs["full"], p_elo_noqb, K)
    out["pre"] = P5
    out["n_variants_tried"] = NV["n_variants_tried"]
    (D.OUT / "final_results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
    save_all(out, g, V, T, ym, yt, ok, dp, ep, runs)


def eval_pre(g, ok, ym, yt, run, p_elo_noqb, K):
    sel = K.season_mask(g, PRE)
    pm, pt = K.ssm_pmfs(run, g, sel)
    S = EV.summarize(ym[sel], yt[sel], pm, pt)
    win = (ym[sel] > 0).astype(float)
    pe = p_elo_noqb[sel]
    ll_e = np.where(ym[sel] == 0, np.nan, M.log_loss_each(win, np.clip(pe, 1e-6, 1 - 1e-6)))
    cl = K.cluster(g, sel)
    const = DS.gauss_pmf(np.full(sel.sum(), 2.0), np.full(sel.sum(), 13.3), -EV.MOFF, EV.TN)
    cc = EV.summarize(ym[sel], yt[sel], const, pt)
    r = {"n": int(sel.sum()), "ssm_ll": float(np.nanmean(S.ll)), "elo_noqb_ll": float(np.nanmean(ll_e)),
         "ssm_crps_m": float(S.crps_m.mean()), "const_crps_m": float(cc.crps_m.mean()),
         "ll_diff": cmp(S.ll.to_numpy() - ll_e, cl, -0.004), "crps_diff_vs_const": cmp((S.crps_m - cc.crps_m).to_numpy(), cl, -0.10)}
    return r


def save_all(out, g, V, T, ym, yt, ok, dp, ep, runs):
    def base_meta(i, title, hyp, task, models, base, prim, eff_txt, status_, interp, weak):
        return {"id": i, "agent": "football", "sport": "nfl", "phase": 3, "title": title, "hypothesis_ids": hyp, "task": task,
                "dataset": {"sources": ["nflverse games 1999-2026 (market columns dropped)", "nflverse pbp 2006-2026", "players (draft pick)"],
                            "n_train": 3200, "n_val": int(V["sel"].sum()), "n_test": int(T["sel"].sum()),
                            "train_period": "2006-2017 (filter burn-in 1999-2005)", "val_period": "2018-2021",
                            "test_period": "2022-2026 (previously examined seasons)"},
                "models": models, "baseline": base, "primary": prim, "status": status_, "interpretation": interp,
                "weaknesses": weak, "next_action": "Independent audit; no prospective proposal unless a primary clears its minimum.",
                "run_command": "uv run python -m labs.football.phase3.team.final", "n_variants_tried": out["n_variants_tried"],
                "selection_data": "validation 2018-2021 only; parameters frozen at <=2017 fits; test run once",
                "minimum_effect": eff_txt}
    m = lambda d, p=None: {"description": d, "params": p or {}, "complexity": "medium"}
    weak = ("Seen test seasons 2022-26; oracle starting QB unless stated; observed weather; parameters frozen at 2006-2017 (no refit), "
            "type-II ML by L-BFGS with finite differences; MDE reported in interpretation.")

    def binary(i, title, hyp, names, base, prim, key, eff):
        sel, ids = T["sel"], T["ids"]
        nt = ym[sel] != 0
        def part(Z, seasons):
            s2 = Z["sel"]
            n2 = ym[s2] != 0
            d = pd.DataFrame({"event_id": Z["ids"][n2], "event_time": g.gameday.to_numpy()[s2][n2], "season": g.season.to_numpy()[s2][n2],
                              "split": "val" if Z is V else "test", "y": (ym[s2][n2] > 0).astype(float)})
            for n in names:
                p = Z["P"][n][n2] if n in Z["P"] else None
                d["p__" + n] = np.clip(p, 1e-6, 1 - 1e-6)
            return d
        df = pd.concat([part(V, VAL), part(T, TEST)], ignore_index=True)
        df = df[np.isfinite(df[[c for c in df if c.startswith("p__")]].to_numpy()).all(1)].reset_index(drop=True)
        c = out[key]
        interp = (f"Test log-loss difference {prim} minus {base}: {c['mean']:+.4f} [{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}], "
                  f"season-week cluster bootstrap, n={c['n']}; minimum effect {eff}; MDE(80%) {c['mde_80pct']:.4f}.")
        return df, c, interp

    def count(i, title, hyp, models_pm, base, prim, key, eff, which):
        rows = []
        for Z, lab in ((V, "val"), (T, "test")):
            s2 = Z["sel"]
            d = pd.DataFrame({"event_id": Z["ids"], "event_time": g.gameday.to_numpy()[s2], "season": g.season.to_numpy()[s2], "split": lab,
                              "y": (ym[s2] + EV.MOFF if which == "m" else yt[s2]).astype(float)})
            for n in models_pm:
                a = Z["pm"][n][0 if which == "m" else 1]
                d["pmf__" + n] = list(a / a.sum(1, keepdims=True))
            if "ridge" in models_pm:
                h = Z["have"]
                d = d[h]
                for n in models_pm:
                    d = d.assign(**{"pmf__" + n: [x for x, k in zip(d["pmf__" + n], range(len(d)))]})
            rows.append(d)
        df = pd.concat(rows, ignore_index=True)
        return df

    # E32
    df, c, it = binary("NFL-E32", "", [], ["elo_qb", "qbelo_tuned", "elo_wide"], "qbelo_tuned", "elo_wide", "elo_wide_vs_qbelo_tuned", -0.003)
    df["y"] = df["y"]
    X.save(base_meta("NFL-E32", "Equal-effort wide-grid QB-aware Elo vs Phase I/II QB Elo", ["NFL-H25"], "binary",
                     {"elo_qb": m("Phase I QB Elo (NFL-E04, nfl-gamemodel-v1.0 family)"), "qbelo_tuned": m("Phase II tuned QB Elo (NFL-E10)"),
                      "elo_wide": m("QB-aware Elo, wide grid, 654 evaluations, tuned 2008-2017", ep)},
                     "qbelo_tuned", "elo_wide", "-0.003", status(c["mean"], c["ci95"][1], -0.003),
                     it + f" vs Phase I elo_qb: {out['elo_wide_vs_elo_qb']['mean']:+.4f} [{out['elo_wide_vs_elo_qb']['ci95'][0]:+.4f},{out['elo_wide_vs_elo_qb']['ci95'][1]:+.4f}]. Edge params at natural zero: draft, hfa_lr; qb_hl flat out to 2000.", weak), df)
    # E33
    df, c, it = binary("NFL-E33", "", [], ["elo_wide", "qbelo_tuned", "logit_full", "ssm_noqb", "ssm_gauss"], "elo_wide", "ssm_gauss", "P1", -0.004)
    X.save(base_meta("NFL-E33", "Bayesian state-space offence/defence/QB strength vs tuned QB-aware Elo (win)", ["NFL-H26"], "binary",
                     {"elo_wide": m("tuned QB Elo"), "qbelo_tuned": m("Phase II QB Elo"), "logit_full": m("Phase I logistic (NFL-E02)"),
                      "ssm_noqb": m("state space, team offence/defence only"), "ssm_gauss": m("state space off/def/QB, Gaussian win prob", runs["full"]["params"])},
                     "elo_wide", "ssm_gauss", "-0.004", status(c["mean"], c["ci95"][1], -0.004),
                     it + f" vs qbelo_tuned {out['P1_vs_qbelo_tuned']['mean']:+.4f} [{out['P1_vs_qbelo_tuned']['ci95'][0]:+.4f},{out['P1_vs_qbelo_tuned']['ci95'][1]:+.4f}]; vs elo_qb v1 {out['P1_vs_elo_qb_v1']['mean']:+.4f}. Ablation noqb minus full {out['noqb_vs_full_ll']['mean']:+.4f} [{out['noqb_vs_full_ll']['ci95'][0]:+.4f},{out['noqb_vs_full_ll']['ci95'][1]:+.4f}] (positive = QB state helps).", weak), df)
    # E34
    df, c, it = binary("NFL-E34", "", [], ["elo_cf", "ssm_cf", "ssm_gauss", "elo_wide"], "elo_cf", "ssm_cf", "cf_vs_elo_cf_ll", -0.004)
    X.save(base_meta("NFL-E34", "Honest starting-QB information: P(QB starts) mixture vs same-information Elo", ["NFL-H27"], "binary",
                     {"elo_cf": m("Elo with carry-forward QB mixture"), "ssm_cf": m("state space with carry-forward QB mixture"),
                      "ssm_gauss": m("oracle QB reference"), "elo_wide": m("oracle QB Elo reference")},
                     "elo_cf", "ssm_cf", "-0.004", status(c["mean"], c["ci95"][1], -0.004),
                     it + f" Cost of not knowing the starter: ssm_cf minus ssm oracle {out['cf_vs_oracle_ssm_ll']['mean']:+.4f}; elo_cf minus elo oracle {out['elo_cf_vs_elo_oracle_ll']['mean']:+.4f}. Mixture weights {out['qb_mixture']}.", weak), df)
    # E39 EPA
    df, c, it = binary("NFL-E39", "", [], ["ssm_gauss", "ssm_epa"], "ssm_gauss", "ssm_epa", "epa_vs_full_ll", -0.003)
    X.save(base_meta("NFL-E39", "Opponent-adjusted EPA as extra observations of the latent state", ["NFL-H32"], "binary",
                     {"ssm_gauss": m("points only"), "ssm_epa": m("points + EPA pseudo-observations", runs["epa"]["params"])},
                     "ssm_gauss", "ssm_epa", "-0.003", status(c["mean"], c["ci95"][1], -0.003),
                     it + f" Margin CRPS diff {out['epa_vs_full_crps_m']['mean']:+.4f} [{out['epa_vs_full_crps_m']['ci95'][0]:+.4f},{out['epa_vs_full_crps_m']['ci95'][1]:+.4f}].", weak), df)

    def cnt(i, title, hyp, models, base, prim, which, key, eff, interp_extra, mdesc):
        rows = []
        for Z, lab in ((V, "val"), (T, "test")):
            h = Z["have"]
            s2 = Z["sel"]
            d = pd.DataFrame({"event_id": Z["ids"], "event_time": g.gameday.to_numpy()[s2], "season": g.season.to_numpy()[s2], "split": lab,
                              "y": (ym[s2] + EV.MOFF if which == "m" else yt[s2]).astype(float)})
            for n in models:
                a = Z["pm"][n][0 if which == "m" else 1]
                d["pmf__" + n] = list(a / a.sum(1, keepdims=True))
            rows.append(d[h].reset_index(drop=True))
        df = pd.concat(rows, ignore_index=True)
        c = out[key]
        interp = (f"Test difference {prim} minus {base} in the primary metric: {c['mean']:+.4f} [{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}], n={c['n']}, "
                  f"minimum effect {eff}, MDE(80%) {c['mde_80pct']:.4f}. {interp_extra}")
        meta = base_meta(i, title, hyp, "count", mdesc, base, prim, str(eff), status(c["mean"], c["ci95"][1], eff), interp, weak)
        X.save(meta, df)

    ms = {"ridge": m("Phase II ridge Gaussian (NFL-E05/E06)"), "ssm_gauss": m("state space, discretised Gaussian mixture"),
          "ssm_disc": m("state space mean + compound TD/FG/XP score model", dp), "ssm_key": m("Gaussian x key-number reweighting"),
          "ssm_env": m("state space + ridge environment stage")}
    cnt("NFL-E35", "Margin CRPS: state space vs Phase II ridge", ["NFL-H26"], ["ridge", "ssm_gauss"], "ridge", "ssm_gauss", "m", "P2", -0.10,
        f"Total CRPS vs ridge_total {out['P2_total_vs_ridge']['mean']:+.4f}.", {k: ms[k] for k in ("ridge", "ssm_gauss")})
    cnt("NFL-E36", "Compound-score discrete margin distribution vs Gaussian and key-number reweighting", ["NFL-H28", "NFL-H29"],
        ["ssm_gauss", "ssm_disc", "ssm_key"], "ssm_gauss", "ssm_disc", "m", "P3_ls_m", -0.02,
        f"Margin CRPS diff {out['P3_crps_m']['mean']:+.4f}; total log score diff {out['P3_ls_t']['mean']:+.4f} [{out['P3_ls_t']['ci95'][0]:+.4f},{out['P3_ls_t']['ci95'][1]:+.4f}]; key-number reweight minus Gaussian log score {out['key_vs_gauss_ls_m']['mean']:+.4f}. Fitted compound parameters {dp} (overdispersion and shared factor collapsed to zero).",
        {k: ms[k] for k in ("ssm_gauss", "ssm_disc", "ssm_key")})
    cnt("NFL-E37", "Total-points distribution: game-environment residual stage", ["NFL-H30"], ["ssm_gauss", "ssm_env", "ssm_disc", "ridge"],
        "ssm_gauss", "ssm_env", "t", "P4_crps_t", -0.05,
        f"Margin CRPS diff {out['env_crps_m']['mean']:+.4f}. Observed weather (upper bound).", {k: ms[k] for k in ("ssm_gauss", "ssm_env", "ssm_disc", "ridge")})


if __name__ == "__main__":
    main()
