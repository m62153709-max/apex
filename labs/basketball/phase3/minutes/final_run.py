"""Frozen evaluation (validation + test rows) and experiment saving for BB-E19 (participation), BB-E20 (unconditional
minutes), BB-E21 (conditional minutes). Usage: python -m ...final_run {predict|save}. `predict` writes intermediates,
`save` scores + saves via apex.experiment.save. Frozen spec: see FROZEN.md."""
import json
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from apex import experiment, SEED, PREDICTIONS
from apex.metrics import log_loss_each, quantile_crps_each, paired_bootstrap
from labs.basketball.phase2 import models as M
from labs.basketball.phase2.exp_player import one_row_per_player
from labs.basketball.phase3.minutes import data as D, features as FE, play as PL, mrun as MR, minutes as MN
from labs.basketball.phase3.minutes.min_val import load
from labs.basketball.phase3.minutes.play_val import eb_cached
from labs.basketball.phase3.minutes.play_val2 import gbm, cap

SEASONS = D.SEASONS_VAL + D.SEASONS_TEST
FROZEN = json.loads((D.P3 / "frozen_cfg.json").read_text()) if (D.P3 / "frozen_cfg.json").exists() else {}
MIX = {"mix_full": {}, "no_slack": {"flags": ("script", "work")}, "no_script": {"flags": ("slack", "work")},
       "no_work": {"flags": ("slack", "script")}, "no_mixture": {"freeze_mix": True}, "homosked": {"hetero": False}, "no_vacfeat": {"vacfeat": False}}


def predict():
    f = load(); e = eb_cached(f); y = f["min"].to_numpy(float); p = f.p.to_numpy()
    ev = f.game_id.astype(str) + "_" + f.athlete_id.astype(str)
    p2 = pd.read_parquet(PREDICTIONS / "BB-E09.parquet").set_index("event_id")
    p15 = pd.read_parquet(PREDICTIONS / "BB-E15.parquet").set_index("event_id")
    X = PL.xgb_frame(f, e); cols = list(X.columns); X = X.to_numpy(np.float32)
    noeb = [i for i, c in enumerate(cols) if c not in ("eb_c", "eb_list", "eb_b2b", "eb_team_q", "prev_played", "prev_listed")]
    Xg, _ = PL.design(f, e)
    lc = M.STATUS_ONEHOT + ["submitted", "share3", "share10", "miss", "vac", "vac_use", "newvac", "opp_vac"]
    Z = f[lc].to_numpy(float); Z[:, lc.index("vac")] /= 100; Z[:, lc.index("vac_use")] /= 100; Z[:, lc.index("newvac")] /= 100; Z[:, lc.index("opp_vac")] /= 100
    played = f.played.to_numpy()
    parts_p, parts_m = [], []
    for s in SEASONS:
        te = (f.season == s).to_numpy(); keep = one_row_per_player(f[f.season == s])
        idx = np.where(te)[0][keep]; te2 = np.zeros(len(f), bool); te2[idx] = True; ok = te2[te]
        tr_p = ((f.season >= 2019) & (f.season < s)).to_numpy(); tr_m = ((f.season >= 2020) & (f.season < s)).to_numpy()
        st = f.status.to_numpy()
        base = pd.DataFrame({"event_id": ev[te2].to_numpy(), "season": s, "game_id": f.game_id[te2].to_numpy(), "tip": f.tip[te2].to_numpy(),
                             "y_play": played[te2], "y_min": y[te2], "p_hb_xgb": p[te2]})
        base["p_phase2_xgb"] = p2.p__xgb.reindex(base.event_id).to_numpy()
        base["p_phase2_logit"] = p2.p__logit_status_recency.reindex(base.event_id).to_numpy()
        base["p_logit_absence"] = LogisticRegression(C=10.0, max_iter=2000).fit(Z[tr_p], played[tr_p]).predict_proba(Z[te2])[:, 1]
        base["p_hb_glm"] = PL.PlayModel(1.0).fit(Xg[tr_p], played[tr_p]).predict(Xg[te2])
        base["p_hb_noEB"] = cap(gbm(700, 6, 0.03).fit(X[tr_p][:, noeb], played[tr_p]).predict_proba(X[te2][:, noeb])[:, 1], st[te2])
        parts_p.append(base); print("play", s, flush=True)
        # minutes
        pm = {"mine": p[te2], "p2": base.p_phase2_xgb.to_numpy()}
        q = {}
        qc = {}
        pl = played[te2] == 1
        for name, kw in MIX.items():
            F, _ = MR.run_mixture(f, p, tr_m, te, **{**FROZEN.get("mix", {}), **kw}); F = F[ok]
            for tag, pp in pm.items():
                if tag == "p2" and name not in ("mix_full",):
                    continue
                q[f"{name}__{tag}"] = MN.uncond_quantiles(F, pp, MR.LEVELS9)
            qc[name] = MN.cond_quantiles(F[pl], [np.full(pl.sum(), l) for l in MR.LEVELS9]).T if False else np.stack(
                [MN.cond_quantiles(F[pl], [np.full(pl.sum(), l)])[:, 0] for l in MR.LEVELS9], axis=1)
            if name in ("mix_full", "no_mixture"):
                rng = np.random.default_rng(SEED); qc[name + "__pit"] = MR.pit(y[te2][pl], F[pl], rng)
        Fb, _ = MR.run_baseline(f, (f.season < s).to_numpy(), te, **FROZEN["base"]); Fb = Fb[ok]
        for tag, pp in pm.items():
            q[f"B2__{tag}"] = MN.uncond_quantiles(Fb, pp, MR.LEVELS9)
        qc["B2"] = np.stack([MN.cond_quantiles(Fb[pl], [np.full(pl.sum(), l)])[:, 0] for l in MR.LEVELS9], axis=1)
        qc["B2__pit"] = MR.pit(y[te2][pl], Fb[pl], np.random.default_rng(SEED))
        m = base[["event_id", "season", "tip", "y_min", "y_play"]].copy()
        for k, v in q.items():
            m["q__" + k] = list(np.round(v, 4))
        m["q__phase2_boost"] = list(np.stack(p15.q__minutes_boost.reindex(m.event_id).to_numpy()))
        m["q__phase2_baseline"] = list(np.stack(p15.q__baseline.reindex(m.event_id).to_numpy()))
        parts_m.append((m, {k: v for k, v in qc.items()}, np.where(pl)[0]))
        print("min", s, flush=True)
    pd.concat(parts_p).to_parquet(D.P3 / "final_play.parquet", index=False)
    pd.concat([a for a, _, _ in parts_m]).to_parquet(D.P3 / "final_min_unc.parquet", index=False)
    rows = []
    for (a, qc, ix) in parts_m:
        c = a.iloc[ix][["event_id", "season", "tip", "y_min"]].copy()
        for k, v in qc.items():
            if k.endswith("__pit"):
                c["pit__" + k[:-5]] = v
            else:
                c["q__" + k] = list(np.round(v, 4))
        rows.append(c)
    pd.concat(rows).to_parquet(D.P3 / "final_min_cond.parquet", index=False)


def vsplit(df):
    return np.where(df.season.isin(D.SEASONS_VAL), "val", "test")


def boot(a, b, df):
    t = df.split == "test"
    d = (a - b)[t.to_numpy()]
    days = pd.to_datetime(df.event_time[t], utc=True).dt.strftime("%Y-%m-%d").to_numpy()
    return paired_bootstrap(d, days)


def save():
    out = {}
    L = MR.LEVELS9
    # ---------------- BB-E19
    d = pd.read_parquet(D.P3 / "final_play.parquet")
    d["split"] = vsplit(d)
    keep = d.p_phase2_xgb.notna()
    d = d[keep].reset_index(drop=True)
    pred = pd.DataFrame({"event_id": d.event_id, "event_time": pd.to_datetime(d.tip, utc=True), "season": d.season, "split": d.split,
                         "y": d.y_play.astype(float)})
    names = {"phase2_xgb": "Phase II xgb (BB-E09)", "logit_absence": "logistic: status, recency, teammate absences, tuned C",
             "phase2_logit": "Phase II logistic (BB-E09 baseline)", "hb_glm": "class-interacted hierarchical logistic (EB rates)",
             "hb_noEB": "boosted, no empirical-Bayes hierarchy features (ablation)", "hb_xgb": "boosted on hierarchical EB features + workload + Kalman state"}
    for k in names:
        pred["p__" + k] = np.clip(d["p_" + k].to_numpy(), 1e-4, 1 - 1e-4)
    t = pred.split == "test"; y = pred.y.to_numpy()
    ll = {k: log_loss_each(y, pred["p__" + k].to_numpy()) for k in names}
    cmp = {b: boot(ll["hb_xgb"], ll[b], pred) for b in names if b != "hb_xgb"}
    out["BB-E19"] = {b: {**c, "val": float((ll["hb_xgb"] - ll[b])[(pred.split == "val").to_numpy()].mean())} for b, c in cmp.items()}
    out["BB-E19_levels"] = {k: float(v[t.to_numpy()].mean()) for k, v in ll.items()}
    worst = max(cmp["phase2_xgb"]["mean"], cmp["logit_absence"]["mean"]); hi = max(cmp["phase2_xgb"]["ci95"][1], cmp["logit_absence"]["ci95"][1])
    st = "Rejected" if cmp["logit_absence"]["ci95"][0] > 0 or cmp["phase2_xgb"]["ci95"][0] > 0 else ("Preliminary" if hi < 0 and -worst >= 0.005 else "Inconclusive")
    _save("BB-E19", "NBA participation: hierarchical EB features vs Phase II xgb and absence-aware logistic", "binary", pred, "logit_absence", "hb_xgb",
          names, st, f"Test log-loss difference hb_xgb minus logit_absence {cmp['logit_absence']['mean']:+.5f} {np.round(cmp['logit_absence']['ci95'],5).tolist()}; minus Phase II xgb {cmp['phase2_xgb']['mean']:+.5f} {np.round(cmp['phase2_xgb']['ci95'],5).tolist()}; EB ablation {cmp['hb_noEB']['mean']:+.5f}. Minimum 0.005 against both.",
          0.005, ablations=[{"removed": "empirical-Bayes hierarchy features", "model": "hb_noEB", "note": "vs hb_xgb"}], n_var=33)
    # ---------------- BB-E20 unconditional minutes
    m = pd.read_parquet(D.P3 / "final_min_unc.parquet"); m = m[m.q__phase2_boost.notna()].reset_index(drop=True)
    m["split"] = vsplit(m)
    pred = pd.DataFrame({"event_id": m.event_id, "event_time": pd.to_datetime(m.tip, utc=True), "season": m.season, "split": m.split, "y": m.y_min.astype(float)})
    qn = {"B2": "B2__mine", "B2_p2p": "B2__p2", "mix_full": "mix_full__mine", "mix_full_p2p": "mix_full__p2", "no_slack": "no_slack__mine",
          "no_script": "no_script__mine", "no_work": "no_work__mine", "no_mixture": "no_mixture__mine", "homosked": "homosked__mine",
          "no_vacfeat": "no_vacfeat__mine"}
    for k, c in qn.items():
        pred["q__" + k] = list(np.stack(m["q__" + c].to_numpy()))
    pred["q__phase2_boost"] = m.q__phase2_boost; pred["q__phase2_baseline"] = m.q__phase2_baseline
    y = pred.y.to_numpy(); cr = {k: quantile_crps_each(y, np.stack(pred["q__" + k].to_numpy()), L) for k in list(qn) + ["phase2_boost", "phase2_baseline"]}
    cmp = {b: boot(cr["mix_full"], cr[b], pred) for b in cr if b != "mix_full"}
    cmp["mix_full_p2p_vs_phase2_boost"] = boot(cr["mix_full_p2p"], cr["phase2_boost"], pred)
    cmp["mix_full_p2p_vs_B2_p2p"] = boot(cr["mix_full_p2p"], cr["B2_p2p"], pred)
    out["BB-E20"] = cmp; out["BB-E20_levels"] = {k: float(v[(pred.split == "test").to_numpy()].mean()) for k, v in cr.items()}
    cov = {k: float(((y >= np.stack(pred["q__" + k].to_numpy())[:, 2]) & (y <= np.stack(pred["q__" + k].to_numpy())[:, 6]))[(pred.split == "test").to_numpy()].mean()) for k in cr}
    out["BB-E20_cov80"] = cov
    b2 = cmp["B2"]; pb = cmp["phase2_boost"]
    st = "Rejected" if b2["ci95"][0] > 0 else ("Preliminary" if b2["ci95"][1] < 0 and -b2["mean"] >= 0.05 else "Inconclusive")
    mn = {"B2": ("tuned ridge on EW/Kalman minutes + teammate absence + rest + binned empirical residuals; availability p from BB-E19 hb_xgb",),
          "B2_p2p": ("B2 with Phase II p_play",), "mix_full": ("conservation-slack two-regime logit-normal mixture; p from hb_xgb",),
          "mix_full_p2p": ("mix_full with Phase II p_play",), "no_slack": ("ablation",), "no_script": ("ablation",), "no_work": ("ablation",),
          "no_mixture": ("ablation",), "homosked": ("ablation",), "no_vacfeat": ("ablation: slack without Phase II vacancy features",),
          "phase2_boost": ("Phase II BB-E15 boosted minutes (stored)",), "phase2_baseline": ("Phase II BB-E15 baseline (stored)",)}
    _save("BB-E20", "NBA minutes (unconditional): conservation mixture vs tuned absence-aware baseline and Phase II boost", "quantile", pred, "B2", "mix_full", mn, st,
          f"Test quantile CRPS (corrected weights) mix_full minus B2 {b2['mean']:+.5f} {np.round(b2['ci95'],5).tolist()}; minus Phase II boost {pb['mean']:+.5f} {np.round(pb['ci95'],5).tolist()}. Minimum 0.05.",
          0.05, levels=L, ablations=[{"removed": k, "model": k, "note": "vs mix_full"} for k in ("no_slack", "no_script", "no_work", "no_mixture", "homosked", "no_vacfeat")], n_var=60)
    # ---------------- BB-E21 conditional minutes
    c = pd.read_parquet(D.P3 / "final_min_cond.parquet"); c["split"] = vsplit(c)
    pred = pd.DataFrame({"event_id": c.event_id, "event_time": pd.to_datetime(c.tip, utc=True), "season": c.season, "split": c.split, "y": c.y_min.astype(float)})
    ks = ["B2", "mix_full", "no_slack", "no_script", "no_work", "no_mixture", "homosked", "no_vacfeat"]
    for k in ks:
        pred["q__" + k] = list(np.sort(np.stack(c["q__" + k].to_numpy()), axis=1))
    y = pred.y.to_numpy(); cr = {k: quantile_crps_each(y, np.stack(pred["q__" + k].to_numpy()), L) for k in ks}
    cmp = {b: boot(cr["mix_full"], cr[b], pred) for b in ks if b != "mix_full"}
    out["BB-E21"] = cmp; out["BB-E21_levels"] = {k: float(v[(pred.split == "test").to_numpy()].mean()) for k, v in cr.items()}
    tt = (pred.split == "test").to_numpy()
    out["BB-E21_pit_deciles"] = {k: np.histogram(c["pit__" + k][tt], bins=10, range=(0, 1))[0].tolist() for k in ("mix_full", "B2")}
    out["BB-E21_cov80"] = {k: float(((y >= np.stack(pred["q__" + k].to_numpy())[:, 2]) & (y <= np.stack(pred["q__" + k].to_numpy())[:, 6]))[tt].mean()) for k in ks}
    b2 = cmp["B2"]
    st = "Rejected" if b2["ci95"][0] > 0 else ("Preliminary" if b2["ci95"][1] < 0 and -b2["mean"] >= 0.05 else "Inconclusive")
    _save("BB-E21", "NBA minutes conditional on playing: conservation mixture vs tuned absence-aware baseline", "quantile", pred, "B2", "mix_full",
          {k: (k,) for k in ks}, st, f"Test conditional quantile CRPS mix_full minus B2 {b2['mean']:+.5f} {np.round(b2['ci95'],5).tolist()}. Minimum 0.05.", 0.05, levels=L,
          ablations=[{"removed": k, "model": k, "note": "vs mix_full"} for k in ks[2:]], n_var=60, cond=True)
    (D.P3 / "final_results.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k.endswith("levels")}, indent=1))


def _save(eid, title, task, pred, base, prim, models, status, interp, mde, levels=None, ablations=None, n_var=0, cond=False):
    meta = {"id": eid, "agent": "basketball", "sport": "nba", "phase": 3, "title": title, "hypothesis_ids": ["BB-M1", "BB-M2", "BB-M3"],
            "task": task, "dataset": {"sources": ["Phase II research frames (sportsdataverse box scores, official NBA injury reports)"], "n_train": None,
            "n_val": int((pred.split == "val").sum()), "n_test": int((pred.split == "test").sum()),
            "train_period": "walk-forward; participation from 2019, minutes from 2020", "val_period": "2023-2024 (all selection)",
            "test_period": "2025-2027 (previously examined seasons; evaluated once with the frozen spec)",
            "population": "conditional on playing (minutes > 0)" if cond else "all candidate player-games, did-not-play = 0"},
            "models": {k: {"description": (v[0] if isinstance(v, tuple) else v), "params": {}, "complexity": 5} for k, v in models.items()},
            "baseline": base, "primary": prim, "status": status, "interpretation": interp,
            "weaknesses": "Seasons previously examined; n_variants_tried=%d (selection_data: validation 2023-24 only). Author status only; availability p for conservation slack is out-of-fold from the same walk-forward scheme; candidate set misses unlisted newcomers." % n_var,
            "next_action": "Independent audit; no prospective plugin change proposed unless gain exceeds minimum.",
            "run_command": "uv run python -m labs.basketball.phase3.minutes.final_run predict && ... save", "n_variants_tried": n_var,
            "selection_data": "validation seasons 2023-2024 walk-forward"}
    if levels: meta["quantile_levels"] = levels
    if ablations: meta["ablations"] = ablations
    experiment.save(meta, pred); print(eid, status, interp, flush=True)


if __name__ == "__main__":
    {"predict": predict, "save": save}[sys.argv[1]]()
