"""Save NFL-E22..E31 from the frozen test runs (run.py tags) via apex.experiment.save.

uv run python -m labs.football.phase3.workload.experiments
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import nbinom

from apex import experiment, metrics as Mx
from labs.football.phase2 import common as C
from labs.football.phase2.players import mixture
from labs.football.phase3.workload import model as M
from labs.football.phase3.workload import run as RN
from labs.football.phase3.workload.common import COUNT, OUT, Q, SPEC, TEST, VAL, scale_of

RUN = "uv run python -m labs.football.phase3.workload.experiments"
IDS = {"targets": "NFL-E23", "rec": "NFL-E24", "rec_yds": "NFL-E25", "carries": "NFL-E26", "rush_yds": "NFL-E27",
       "pass_att": "NFL-E28", "pass_yds": "NFL-E29"}
HYP = {"targets": "NFL-H26", "rec": "NFL-H26", "rec_yds": "NFL-H27", "carries": "NFL-H28", "rush_yds": "NFL-H27",
       "pass_att": "NFL-H29", "pass_yds": "NFL-H29"}
ABL = {"no_absence": "teammate availability not simulated (everyone plays; no redistribution from absences)",
       "no_lim": "no limited-role regime", "no_qb": "no QB effect on catch rate / yards per catch",
       "no_script": "no game-script noise or pass/rush correlation in team volume", "frailty_on": "team-game yardage frailty sf=0.15"}
CFG = json.loads((OUT / "baseline_config.json").read_text())
NVAR = sum(v["evaluated"] for v in CFG.values()) + 2 + len(ABL)
WEAK = ("Test seasons 2022-2026 are previously examined (seen in Phase I and II); selection used 2018-2021 only (sf in {0.15,0}; "
        "baseline coordinate descent). 2026 week 14 excluded (frozen raw files lack week-14 snaps; 402 rows mislabelled did-not-play). "
        "Candidates exclude new arrivals without a snap in the team's last four games (as Phase II). Weather is observed wind/dome/cold, "
        "no precipitation. Yardage per event is iid given player mean (no player-specific boom/bust beyond the mean tilt). QB passing "
        "yards and receiver yards are simulated separately (shared volume only), not constrained to sum. Phase II p(play) is reused. "
        f"n_variants_tried={NVAR}. Players' p(play) from final Friday report, not gameday inactives.")


def models(extra=()):
    d = {"p2base": "Phase II tuned baseline (rescored)", "p2prim": "Phase II primary (qgb/mc/blend, rescored)",
         "tuned": "Phase III tuned baseline: wide half-life grid, absence renormalisation, own/opponent volume blend",
         "structural": "team-game generative simulation (see prereg)"}
    d.update({k: ABL[k] for k in extra})
    return {k: {"description": v, "params": {}, "complexity": "high" if k != "tuned" else "medium"} for k, v in d.items()}


def status(mean, hi, minimum):
    return "Rejected" if mean >= 0 else "Preliminary" if hi < 0 and mean <= -abs(minimum) else "Inconclusive"


def boot(diff, d):
    a = Mx.paired_bootstrap(diff, d.date.astype(str).to_numpy())
    b = Mx.paired_bootstrap(diff, d.game_id.to_numpy())
    lo, hi = min(a["ci95"][0], b["ci95"][0]), max(a["ci95"][1], b["ci95"][1])
    return {"mean": a["mean"], "ci95": [lo, hi], "p": max(a["p"], b["p"]), "n": a["n"]}


def pit(d, col="q39_sim"):
    q = np.stack(d[col].to_numpy())
    lv = M.LV39
    y = d.y.to_numpy(float)
    u = np.array([np.interp(v, r, lv, left=0.0, right=1.0) for v, r in zip(y, q)])
    return np.histogram(u, bins=10, range=(0, 1))[0] / len(u)


def logscore(d, st, rnb):
    cap = M.CAP[st]
    pm = np.stack(d.pmf_sim.to_numpy())
    pm = (pm + 1e-3) / (pm + 1e-3).sum(1, keepdims=True)
    y = np.minimum(d.y.to_numpy(int), cap)
    ls = -np.log(pm[np.arange(len(y)), y])
    mu = np.clip(d.mu_base.to_numpy(float), 0.05, None)
    k = np.arange(cap + 1)
    nb = nbinom.pmf(k[None, :], rnb, (rnb / (rnb + mu))[:, None])
    nb[:, -1] += 1 - nb.sum(1)
    nb = np.clip(nb, 1e-6, 1)
    lb = -np.log(nb[np.arange(len(y)), y])
    return ls, lb


def nb_r(R, st):
    bp = RN.baseline_preds(R, VAL)[st].merge(R[["event_id", f"y_{st}", "played"]], on="event_id")
    bp = bp[bp.played == 1]
    mu, y = bp.mu_base.to_numpy(float), bp[f"y_{st}"].to_numpy(float)
    ex = np.sum((y - mu) ** 2 - mu)
    return float(np.clip(np.sum(mu ** 2) / ex, 0.5, 1e4)) if ex > 0 else 1e4


def qframe(d, models_cols):
    f = pd.DataFrame({"event_id": d.event_id, "event_time": d.date, "season": d.season, "split": "test", "y": d.y.astype(float),
                      "group__pos": d.pos})
    for k, c in models_cols.items():
        f["q__" + k] = list(np.round(np.stack(d[c].to_numpy()), 3))
    return f


def main():
    R = M.prep_all()
    tabs = RN.table(R, "final", TEST)
    abl_tabs = {k: RN.table(R, k, TEST, with_p2=False) for k in ABL}
    sc = {st: scale_of(R, st) for st in SPEC}
    results, holm = {}, []
    # ------------------------------------------------ E23..E29
    for st, eid in IDS.items():
        d = tabs[st].dropna(subset=["q_p2base", "q_p2prim"]).reset_index(drop=True)
        cols = {"p2base": "q_p2base", "p2prim": "q_p2prim", "tuned": "q_base", "structural": "q_sim"}
        for k in ABL:
            a = abl_tabs[k][st][["event_id", "q_sim"]].rename(columns={"q_sim": "q_" + k})
            d = d.merge(a, on="event_id", how="inner")
            cols[k] = "q_" + k
        f = qframe(d, cols)
        L = {k: RN.crps_of(d, c) for k, c in cols.items()}
        minimum = 0.01 * float(L["tuned"].mean())
        vs = {k: boot(L["structural"] - L[k], d) for k in cols if k != "structural"}
        cov = {k: [float(np.mean((d.y >= np.stack(d[c].to_numpy())[:, a]) & (d.y <= np.stack(d[c].to_numpy())[:, 8 - a]))) for a in (3, 1)]
               for k, c in cols.items() if k in ("tuned", "structural", "p2prim")}
        txt = (f"Test CRPS (conditional on playing, n={len(d)}): p2base {L['p2base'].mean():.4f}, p2prim {L['p2prim'].mean():.4f}, "
               f"tuned {L['tuned'].mean():.4f}, structural {L['structural'].mean():.4f}. structural minus tuned "
               f"{vs['tuned']['mean']:+.4f} [{vs['tuned']['ci95'][0]:+.4f},{vs['tuned']['ci95'][1]:+.4f}] (minimum {-minimum:+.4f}); minus p2prim "
               f"{vs['p2prim']['mean']:+.4f} [{vs['p2prim']['ci95'][0]:+.4f},{vs['p2prim']['ci95'][1]:+.4f}]; minus p2base "
               f"{vs['p2base']['mean']:+.4f} [{vs['p2base']['ci95'][0]:+.4f},{vs['p2base']['ci95'][1]:+.4f}]. Ablations (structural minus ablation; "
               + "; ".join(f"{k} {vs[k]['mean']:+.4f}" for k in ABL) + "). "
               f"50%/90% coverage tuned {cov['tuned'][0]:.3f}/{cov['tuned'][1]:.3f}, structural {cov['structural'][0]:.3f}/{cov['structural'][1]:.3f}, "
               f"p2prim {cov['p2prim'][0]:.3f}/{cov['p2prim'][1]:.3f}. PIT deciles structural {np.round(pit(d), 3).tolist()}.")
        if st in COUNT:
            ls, lb = logscore(d, st, nb_r(R, st))
            cb = boot(ls - lb, d)
            txt += f" Log score structural minus negative-binomial-around-tuned-mean {cb['mean']:+.4f} [{cb['ci95'][0]:+.4f},{cb['ci95'][1]:+.4f}]."
            results[st + "_ls"] = cb
        results[st] = {"vs_tuned": vs["tuned"], "vs_p2prim": vs["p2prim"], "vs_p2base": vs["p2base"], "min": minimum, "crps": {k: float(v.mean()) for k, v in L.items()},
                       "abl": {k: vs[k] for k in ABL}, "cov": cov, "n": len(d)}
        holm.append((st, vs["tuned"]["p"]))
        stt = status(vs["tuned"]["mean"], vs["tuned"]["ci95"][1], minimum)
        meta = {"id": eid, "agent": "football", "sport": "nfl", "phase": 3, "title": f"Structural workload simulation: {st}",
                "hypothesis_ids": [HYP[st]], "task": "quantile", "quantile_levels": C.QS,
                "dataset": {"sources": ["nflverse stats_player", "snap_counts", "injuries", "pbp", "schedules"], "n_train": 0, "n_val": 0,
                            "n_test": len(f), "train_period": "2013-(s-1) walk-forward", "val_period": "2018-2021 (selection only)",
                            "test_period": "2022-2026 (previously examined seasons)", "selection_data": "validation 2018-2021"},
                "models": models(ABL), "baseline": "tuned", "primary": "structural", "status": stt, "interpretation": txt,
                "weaknesses": WEAK, "next_action": "Auditor review; prospective only if a gain over tuned clears the minimum.",
                "run_command": RUN, "n_variants_tried": NVAR,
                "ablations": [{"removed": ABL[k], "model": k, "note": "compare with structural"} for k in ABL]}
        experiment.save(meta, f)
        print(eid, stt, txt[:300], flush=True)
    # ------------------------------------------------ E22 baseline retune (stacked, standardised)
    parts, L22 = [], {}
    for st in SPEC:
        d = tabs[st].dropna(subset=["q_p2base", "q_p2prim"]).copy()
        d["event_id"] = st + "|" + d.event_id
        d["y"] = d.y / sc[st]
        for c in ("q_p2base", "q_p2prim", "q_base"):
            d[c] = [np.asarray(x) / sc[st] for x in d[c]]
        d["st"] = st
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    cols = {"p2base": "q_p2base", "p2prim": "q_p2prim", "tuned": "q_base"}
    f = qframe(d, cols)
    f["group__pos"] = d.st
    L = {k: RN.crps_of(d, c) for k, c in cols.items()}
    minimum = 0.01 * float(L["p2base"].mean())
    bt = boot(L["tuned"] - L["p2base"], d)
    per = {st: (float(RN.crps_of(x, "q_base").mean() - RN.crps_of(x, "q_p2base").mean())) for st, x in tabs.items() for x in [x.dropna(subset=["q_p2base"])]}
    bp = boot(L["tuned"] - L["p2prim"], d)
    txt = (f"Standardised CRPS (y and quantiles divided by the 2013-17 conditional sd), test n={len(d)}: p2base {L['p2base'].mean():.4f}, "
           f"p2prim {L['p2prim'].mean():.4f}, tuned {L['tuned'].mean():.4f}. tuned minus p2base {bt['mean']:+.4f} [{bt['ci95'][0]:+.4f},{bt['ci95'][1]:+.4f}] "
           f"(minimum {-minimum:+.4f}); tuned minus p2prim {bp['mean']:+.4f} [{bp['ci95'][0]:+.4f},{bp['ci95'][1]:+.4f}]. Per-stat raw CRPS tuned minus p2base: "
           + ", ".join(f"{k} {v:+.4f}" for k, v in per.items()) + ". Tuned half-lives (games): " + ", ".join(f"{k} {v['hl']}" for k, v in CFG.items()) + ".")
    results["E22"] = {"tuned_vs_p2base": bt, "tuned_vs_p2prim": bp, "per": per}
    stt = status(bt["mean"], bt["ci95"][1], minimum)
    meta = {"id": "NFL-E22", "agent": "football", "sport": "nfl", "phase": 3, "title": "Strong baseline retune (wide grid, absence renormalisation) vs Phase II baseline",
            "hypothesis_ids": ["NFL-H25"], "task": "quantile", "quantile_levels": C.QS,
            "dataset": {"sources": ["nflverse stats_player", "snap_counts", "injuries"], "n_train": 0, "n_val": 0, "n_test": len(f),
                        "train_period": "2013-(s-1)", "val_period": "2018-2021", "test_period": "2022-2026 (previously examined)", "selection_data": "validation 2018-2021"},
            "models": {k: v for k, v in models().items() if k != "structural"}, "baseline": "p2base", "primary": "tuned", "status": stt,
            "interpretation": txt, "weaknesses": WEAK + " Stacked across stats after standardisation; group__pos holds the stat name.",
            "next_action": "Use tuned as the benchmark for any workload claim.", "run_command": RUN, "n_variants_tried": NVAR}
    experiment.save(meta, f)
    print("NFL-E22", stt, txt[:300], flush=True)
    # ------------------------------------------------ E30 unconditional mixtures (receiver/rusher stats)
    sim = RN.load_sim("final", TEST)
    parts = []
    for st in ("targets", "rec", "rec_yds", "carries", "rush_yds"):
        u = R[R["pop_" + st].to_numpy() & (R.season >= 2022).to_numpy() & (R.added == 0).to_numpy()][["event_id", "season", "date", "game_id", "pos", f"y_{st}", "p_play"]]
        u = u.rename(columns={f"y_{st}": "y"}).merge(sim[sim.stat == st][["event_id", "q9"]].rename(columns={"q9": "q_sim"}), on="event_id")
        u = u.merge(RN.baseline_preds(R, TEST)[st][["event_id", "q_base"]], on="event_id")
        for c in ("q_sim", "q_base"):
            u[c] = list(mixture(np.stack(u[c].to_numpy()), u.p_play.to_numpy()) / sc[st])
        u["y"] = u.y / sc[st]
        u["event_id"] = st + "|" + u.event_id
        u["st"] = st
        parts.append(u)
    d = pd.concat(parts, ignore_index=True)
    f = qframe(d, {"tuned": "q_base", "structural": "q_sim"})
    f["group__pos"] = d.st
    L = {k: RN.crps_of(d, c) for k, c in (("tuned", "q_base"), ("structural", "q_sim"))}
    minimum = 0.01 * float(L["tuned"].mean())
    bu = boot(L["structural"] - L["tuned"], d)
    per = {st: float(RN.crps_of(x, "q_sim").mean() - RN.crps_of(x, "q_base").mean()) for st, x in d.groupby("st")}
    results["E30"] = {"vs_tuned": bu, "per": per, "min": minimum}
    txt = (f"Unconditional (point mass at zero via Phase II p(play), n={len(d)}), standardised CRPS tuned {L['tuned'].mean():.4f}, structural "
           f"{L['structural'].mean():.4f}; difference {bu['mean']:+.4f} [{bu['ci95'][0]:+.4f},{bu['ci95'][1]:+.4f}] (minimum {-minimum:+.4f}). Per stat: "
           + ", ".join(f"{k} {v:+.4f}" for k, v in per.items()) + ". The Phase II unconditional predictions were not saved, so that comparator is absent.")
    stt = status(bu["mean"], bu["ci95"][1], minimum)
    meta = {"id": "NFL-E30", "agent": "football", "sport": "nfl", "phase": 3, "title": "Unconditional workload distributions: p(play) mixture", "hypothesis_ids": ["NFL-H30"],
            "task": "quantile", "quantile_levels": C.QS,
            "dataset": {"sources": ["nflverse"], "n_train": 0, "n_val": 0, "n_test": len(f), "train_period": "2013-(s-1)", "val_period": "2018-2021",
                        "test_period": "2022-2026 (previously examined)", "selection_data": "validation 2018-2021"},
            "models": {k: v for k, v in models().items() if k in ("tuned", "structural")}, "baseline": "tuned", "primary": "structural", "status": stt,
            "interpretation": txt, "weaknesses": WEAK, "next_action": "Report with E23-E27.", "run_command": RUN, "n_variants_tried": NVAR}
    experiment.save(meta, f)
    print("NFL-E30", stt, txt[:300], flush=True)
    # ------------------------------------------------ E31 dependence
    P = pd.concat([pd.read_parquet(OUT / f"pairs_final_{s}.parquet") for s in TEST], ignore_index=True)
    ys = R.set_index("event_id")[["y_pass_yds", "y_rec", "y_rec_yds", "y_carries", "y_rush_yds", "played", "date", "season", "game_id"]]
    rows = []
    for r in P.itertuples():
        a, b = ys.loc[r.ev1], ys.loc[r.ev2]
        if a.played != 1 or b.played != 1:
            continue
        v1, v2 = {"rec_recyds": (a.y_rec, a.y_rec_yds), "car_rushyds": (a.y_carries, a.y_rush_yds), "qb_rec": (a.y_pass_yds, b.y_rec_yds)}[r.tag]
        rows.append({"event_id": f"{r.tag}|{r.ev1}|{r.ev2}", "event_time": a.date, "season": int(a.season), "split": "test",
                     "y": float((v1 > r.m1) and (v2 > r.m2)), "p__independent": float(np.clip(r.p1 * r.p2, 0.01, 0.99)),
                     "p__structural": float(np.clip(r.pj, 0.01, 0.99)), "group__pos": r.tag, "game_id": a.game_id, "date": a.date})
    f = pd.DataFrame(rows)
    ll = lambda c: Mx.log_loss_each(f.y.to_numpy(), f[c].to_numpy())
    dd = f.rename(columns={})
    bj = boot(ll("p__structural") - ll("p__independent"), dd)
    per = {t: float((Mx.log_loss_each(x.y.to_numpy(), x.p__structural.to_numpy()) - Mx.log_loss_each(x.y.to_numpy(), x.p__independent.to_numpy())).mean()) for t, x in f.groupby("group__pos")}
    results["E31"] = {"vs_independent": bj, "per": per, "n": len(f)}
    txt = (f"Test log loss structural minus independent (product of the simulation's own marginals): {bj['mean']:+.4f} [{bj['ci95'][0]:+.4f},{bj['ci95'][1]:+.4f}], n={len(f)}; "
           f"minimum -0.0030. Per pair type: " + ", ".join(f"{k} {v:+.4f}" for k, v in per.items()) + ". Events: both variables above their own simulated medians.")
    stt = status(bj["mean"], bj["ci95"][1], 0.003)
    meta = {"id": "NFL-E31", "agent": "football", "sport": "nfl", "phase": 3, "title": "Within-team and own-stat dependence from the joint simulation",
            "hypothesis_ids": ["NFL-H31"], "task": "binary",
            "dataset": {"sources": ["nflverse"], "n_train": 0, "n_val": 0, "n_test": len(f), "train_period": "2013-(s-1)", "val_period": "2018-2021",
                        "test_period": "2022-2026 (previously examined)", "selection_data": "validation 2018-2021"},
            "models": {"independent": {"description": "product of simulated marginal exceedance probabilities", "params": {}, "complexity": "low"},
                       "structural": {"description": "simulated joint exceedance probability", "params": {}, "complexity": "high"}},
            "baseline": "independent", "primary": "structural", "status": stt, "interpretation": txt,
            "weaknesses": WEAK + " Narrow: dependence only through shared volume, shares constraint and own counts; pairs are conditional on both playing.",
            "next_action": "None unless broadened.", "run_command": RUN, "n_variants_tried": NVAR}
    experiment.save(meta, f.drop(columns=["game_id", "date"]))
    print("NFL-E31", stt, txt[:300], flush=True)
    # Holm
    ps = sorted(holm, key=lambda x: x[1])
    adj, run = {}, 0.0
    for i, (st, p) in enumerate(ps):
        run = max(run, min(1.0, p * (len(ps) - i)))
        adj[st] = run
    results["holm_p"] = adj
    (OUT / "final_results.json").write_text(json.dumps(results, indent=1, default=float))
    print("holm", adj)


if __name__ == "__main__":
    main()
