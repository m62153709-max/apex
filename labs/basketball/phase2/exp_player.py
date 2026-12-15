"""BB-E09..E16: NBA participation, player stat distributions (unconditional), minutes and the joint total."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from apex import experiment
from apex.metrics import log_loss, pmf_scores, quantile_crps_each
from labs.basketball.phase2 import joint as J, learners as L, models as M, research as R
from labs.basketball.phase2.data import OUT, STATS

RUN = "uv run python -m labs.basketball.phase2.research && uv run python -m labs.basketball.phase2.exp_player"
MIN_LEVELS = [.025, .05, .1, .25, .5, .75, .9, .95, .975]
MIN_GBM = {"n": 600, "depth": 5}
RATE_GBM = {"n": 320, "depth": 4}
ABSENCE = M.TEAM + M.STATUS_ONEHOT + ["submitted"]
SOURCES = ["sportsdataverse-data NBA player box/team box/schedules (CC-BY-4.0, ESPN-derived)",
           "sportsdataverse nba_stats_injury_report (official NBA reports)", "ESPN public scoreboard and game summaries"]
STATUS = {"pts": ("BB-E10", "points", 0.03), "reb": ("BB-E11", "rebounds", 0.01), "ast": ("BB-E12", "assists", 0.008),
          "fg3m": ("BB-E13", "three-pointers made", 0.003), "fg3a": ("BB-E14", "three-point attempts", 0.008)}


def minute_models(f, s):
    """Fit minutes models on seasons before s; return predictor of (name -> (mhat, conditional minute nodes))."""
    tr = f[(f.season >= 2015) & (f.season < s) & (f.played == 1)]
    y = tr["min"].to_numpy(float)
    lin = M.fit_linear_minutes(tr)
    gbm = M.reg(**MIN_GBM).fit(tr[M.MINF], y)
    spread = {"lin": M.fit_minutes_spread(M.linear_minutes(lin, tr), y),
              "gbm": M.fit_minutes_spread(gbm.predict(tr[M.MINF]), y)}

    def predict(te):
        a = M.linear_minutes(lin, te)
        b = np.clip(gbm.predict(te[M.MINF]), 1, 44)
        return {"lin": (a, M.minute_nodes(spread["lin"], a)), "gbm": (b, M.minute_nodes(spread["gbm"], b))}

    return predict


def season_fit(f, s, par, full):
    """All models for evaluation season s (trained on earlier seasons only)."""
    tr_status = f[(f.season >= 2019) & (f.season < s)]
    te = f[f.season == s].reset_index(drop=True)
    pp = M.p_play(M.fit_pplay(tr_status), te)
    logit = LogisticRegression(C=1.0, max_iter=2000)
    lc = M.STATUS_ONEHOT + ["submitted", "share3", "share10", "miss"]
    logit.fit(tr_status[lc].to_numpy(float), tr_status.played)
    base_pp = logit.predict_proba(te[lc].to_numpy(float))[:, 1]
    predict = minute_models(f, s)
    mins = predict(te)
    out = {"te": te, "pp": pp, "base_pp": base_pp, "mins": mins}
    if not full:
        return out
    pl = f[(f.season >= 2015) & (f.season < s) & (f.played == 1)].reset_index(drop=True)
    pl["mhat"] = predict(pl)["gbm"][0]
    te["mhat"] = mins["gbm"][0]
    ex_tr, ex_te = L.rate_features(pl, par), L.rate_features(te, par)
    x_tr, x_te = pd.concat([pl, ex_tr], axis=1), pd.concat([te, ex_te], axis=1)
    cols = L.boost_cols(ex_tr.columns)
    y_min = pl["min"].to_numpy(float)

    # ablation: the same pipeline without injury-status and teammate/opponent availability features
    minf2 = [c for c in M.MINF if c not in ABSENCE]
    g2 = M.reg(**MIN_GBM).fit(pl[minf2], y_min)
    m2 = np.clip(g2.predict(te[minf2]), 1, 44)
    nodes2 = M.minute_nodes(M.fit_minutes_spread(g2.predict(pl[minf2]), y_min), m2)
    x2_tr, x2_te = x_tr.copy(), x_te.copy()
    x2_tr["mhat"], x2_te["mhat"] = g2.predict(pl[minf2]), m2
    cols2 = [c for c in cols if c not in ABSENCE]
    out["mins"]["gbm_no_absence"] = (m2, nodes2)

    qm = L.fit_quantile(x_tr[M.MINF], y_min)
    q = np.sort(np.clip(qm.predict(x_te[M.MINF]), 0.3, 58), axis=1)
    lv = (np.arange(M.NODES) + 0.5) / M.NODES
    out["mins"]["gbm_quantile"] = (q[:, 6], np.stack([np.interp(lv, L.QLV, row) for row in q]))

    rates, sizes = {}, {}
    for st in STATS:
        y = pl[st].to_numpy(float)
        d, k = par["rate"][st]
        b_tr, b_te = M.rate(pl, st, d, k, par["prior"]), M.rate(te, st, d, k, par["prior"])
        rates[("baseline", st)], sizes[("baseline", st)] = b_te, M.fit_size(y, b_tr * y_min)
        glm = L.fit_glm(pl, y, y_min, st, par)
        rates[("glm", st)] = L.glm_rate(glm, te, st, par)
        sizes[("glm", st)] = M.fit_size(y, L.glm_rate(glm, pl, st, par) * y_min)
        for tag, a, b, c in (("boost", x_tr, x_te, cols), ("noabs", x2_tr, x2_te, cols2)):
            bm = L.fit_boost(a[c], y, b_tr, y_min, **RATE_GBM)
            rates[(tag, st)] = L.boost_rate(bm, b[c], b_te)
            sizes[(tag, st)] = M.fit_size(y, L.boost_rate(bm, a[c], b_tr) * y_min)
    qpm = {st: L.quantile_pmf(L.fit_quantile(x_tr[cols], pl[st]), x_te[cols], M.KMAX[st]) for st in ("pts", "reb", "ast")}
    out.update(rates=rates, sizes=sizes, quantile_pmf=qpm)

    # joint pts+reb+ast
    boost_tr = {}
    for st in J.PARTS:
        d, k = par["rate"][st]
        boost_tr[st] = M.rate(pl, st, d, k, par["prior"])
    pra_tr = (pl.pts + pl.reb + pl.ast).to_numpy(float)
    bsize = {st: sizes[("boost", st)] for st in J.PARTS}
    # shape chosen with baseline rates (out-of-fold-like: boosted rates would be in-sample here)
    shape, ll = J.fit_shape(pra_tr, boost_tr, y_min, bsize)
    nodes = out["mins"]["gbm"][1]
    br = {st: rates[("boost", st)] for st in J.PARTS}
    marg = [M.pmf(br[st], nodes, bsize[st], M.KMAX[st]) for st in J.PARTS]
    direct_tr = sum(boost_tr.values())
    direct_te = sum(br.values())
    dsize = M.fit_size(pra_tr, direct_tr * y_min)
    out["joint"] = {"independent": J.convolve_marginals(marg),
                    "shared_minutes": J.joint_pmf(br, nodes, bsize, np.inf),
                    "shared_minutes_gamma": J.joint_pmf(br, nodes, bsize, shape),
                    "direct_total_nb": M.pmf(direct_te, nodes, dsize, M.KMAX["pra"], chunk=2000)}
    out["shape"] = shape
    return out


def uncond_quantiles(nodes, pp, levels):
    lv = (np.arange(M.NODES) + 0.5) / M.NODES
    srt = np.sort(nodes, axis=1)
    out = np.zeros((len(pp), len(levels)))
    for i, (row, p) in enumerate(zip(srt, pp)):
        u = (np.asarray(levels) - (1 - p)) / max(p, 1e-9)
        out[i] = np.where(u <= 0, 0.0, np.interp(u, lv, row))
    return out


def rows_list(a):
    a = np.round(np.where(a < 2e-6, 0, a).astype(float), 6)
    a /= a.sum(1, keepdims=True)
    return list(a)


def frame_meta(te, y):
    return {"event_id": (te.game_id.astype(str) + "_" + te.athlete_id.astype(str)).to_numpy(),
            "event_time": te.tip.to_numpy(), "season": te.season.to_numpy(),
            "split": np.where(te.season.isin(R.SEASONS_VAL), "val", "test"), "y": np.asarray(y, float),
            "group__appeared": te.played.to_numpy()}


def dataset(df, note):
    return {"sources": SOURCES, "n_train": None, "n_val": int((df.split == "val").sum()),
            "n_test": int((df.split == "test").sum()), "train_period": "walk-forward: all seasons before the one predicted "
            "(status-aware from 2019, minutes and rates from 2015)", "val_period": "2023-2024", "test_period": "2025-2027",
            "population": note}


def verdict(df, task, base, prim, mde, levels=None):
    """Author status from the pre-registered rule."""
    from apex.metrics import paired_bootstrap, log_loss_each
    t = df[df.split == "test"]
    y = t.y.to_numpy(float)
    if task == "binary":
        a, b = log_loss_each(y, t["p__" + prim].to_numpy(float)), log_loss_each(y, t["p__" + base].to_numpy(float))
    elif task == "count":
        a, b = (pmf_scores(y, np.stack(t["pmf__" + m].to_numpy()))[0] for m in (prim, base))
    else:
        a, b = (quantile_crps_each(y, np.stack(t["q__" + m].to_numpy()), np.asarray(levels)) for m in (prim, base))
    c = paired_bootstrap(a - b, pd.to_datetime(t.event_time, utc=True).dt.strftime("%Y-%m-%d").to_numpy())
    lo, hi = c["ci95"]
    if c["mean"] > 0 and lo > 0:
        return "Rejected", c
    return ("Preliminary" if hi < 0 and -c["mean"] >= mde else "Inconclusive"), c


COMMON_WEAK = ("Test seasons 2025-2027 were already scored in Phase I (not fresh). Injury archive timestamps are taken "
               "at face value. First-time-for-the-team players not on the report are outside the population. "
               "Unconditional scores are dominated partly by the participation model, which all stat models share.")


def save(exp_id, title, task, df, base, prim, models, mde, hyps, note, weak="", levels=None, ablations=None):
    status, c = verdict(df, task, base, prim, mde, levels)
    meta = {"id": exp_id, "agent": "basketball", "sport": "nba", "phase": 2, "title": title, "hypothesis_ids": hyps,
            "task": task, "dataset": dataset(df, note), "models": models, "baseline": base, "primary": prim,
            "status": status, "interpretation": f"Test loss difference primary-baseline {c['mean']:+.5f} "
            f"[{c['ci95'][0]:+.5f}, {c['ci95'][1]:+.5f}] (pre-registered minimum {mde}).",
            "weaknesses": (COMMON_WEAK + " " + weak).strip(),
            "next_action": "Independent audit; score prospective ledger.", "run_command": RUN}
    if levels:
        meta["quantile_levels"] = levels
    if ablations:
        meta["ablations"] = ablations
    experiment.save(meta, df)
    print(exp_id, status, meta["interpretation"], flush=True)


def desc(d):
    return {k: {"description": v[0], "params": v[1] if len(v) > 1 else {}, "complexity": v[2] if len(v) > 2 else 5}
            for k, v in d.items()}


def one_row_per_player(te):
    """A traded player can be a candidate for two teams in one game (old rotation and new team's report). Keep the
    report-listed row; the rule uses pre-game information only."""
    te = te.reset_index(drop=True)
    order = te.sort_values("status", ascending=False, kind="stable")
    return (~order.duplicated(["game_id", "athlete_id"])).sort_index().to_numpy()


def season_tables(f, s, par, names):
    """Prediction tables for one season, checkpointed under data/processed so an interrupted run can resume."""
    path = OUT / f"season_tables_{s}.pkl"
    if path.exists():
        return pd.read_pickle(path)
    o = season_fit(f, s, par, full=True)
    te, pp = o["te"], o["pp"]
    part = {"shape": o["shape"], "acc": {}}
    part["pp"] = pd.DataFrame({**frame_meta(te, te.played), "p__logit_status_recency": o["base_pp"], "p__xgb": pp})
    for st in STATS:
        cols = frame_meta(te, te[st])
        for tag, nm in names.items():
            mk = {"baseline": "lin", "glm": "lin", "boost": "gbm", "noabs": "gbm_no_absence"}[tag]
            p = M.pmf(o["rates"][(tag, st)], o["mins"][mk][1], o["sizes"][(tag, st)], M.KMAX[st])
            cols["pmf__" + nm] = rows_list(M.unconditional(p, pp))
        if st in o["quantile_pmf"]:
            cols["pmf__quantile_boost"] = rows_list(M.unconditional(o["quantile_pmf"][st], pp))
        part["acc"][st] = pd.DataFrame(cols)
    cols = frame_meta(te, te["min"])
    for mk, nm in (("lin", "baseline"), ("gbm", "minutes_boost"), ("gbm_quantile", "quantile_boost"),
                   ("gbm_no_absence", "boost_no_absence")):
        cols["q__" + nm] = list(np.round(uncond_quantiles(o["mins"][mk][1], pp, MIN_LEVELS), 3))
    part["min"] = pd.DataFrame(cols)
    cols = frame_meta(te, te.pts + te.reb + te.ast)
    for nm, p in o["joint"].items():
        cols["pmf__" + nm] = rows_list(M.unconditional(p, pp))
    part["joint"] = pd.DataFrame(cols)
    pd.to_pickle(part, path)
    return part


def main():
    par = json.loads(M.PARAMS.read_text())
    frames = {h: R.frame_at(h) for h in (1, 6, 24)}
    f = frames[1]
    acc, joint_acc, min_acc, pp_acc, shapes = {}, {}, {}, [], {}
    names = {"baseline": "baseline", "glm": "glm_hier_opp", "boost": "minutes_rate_boost", "noabs": "boost_no_absence"}
    for s in R.SEASONS_VAL + R.SEASONS_TEST:
        o = season_tables(f, s, par, names)
        shapes[s] = o["shape"]
        keep = one_row_per_player(f[f.season == s])
        o = {"shape": o["shape"], "pp": o["pp"][keep], "min": o["min"][keep], "joint": o["joint"][keep],
             "acc": {st: d[keep] for st, d in o["acc"].items()}}
        pp_acc.append(o["pp"])
        for st in STATS:
            acc.setdefault(st, []).append(o["acc"][st])
        min_acc[s], joint_acc[s] = o["min"], o["joint"]
        print("season", s, "done; shared-factor shape", o["shape"], flush=True)

    note = "all candidate player-games (unconditional; did-not-play counts as 0)"
    df = pd.concat(pp_acc, ignore_index=True)
    save("BB-E09", "NBA player participation probability (official report + history)", "binary", df,
         "logit_status_recency", "xgb",
         desc({"logit_status_recency": ("logistic on report status, submitted flag, recent participation", {}, 2),
               "xgb": ("xgboost on status, participation history, minutes history", {}, 6)}),
         0.005, ["BB-H17"], note)
    stat_models = desc({
        "baseline": ("shrunk exponentially weighted per-minute rate x tuned linear minutes; NB; shared p_play",
                     {"rate_decay_k": par["rate"]}, 2),
        "glm_hier_opp": ("Poisson GLM adjustment: long/short memory, position prior, opponent allowed, pace", {}, 4),
        "minutes_rate_boost": ("boosted minutes (teammate availability) x boosted per-minute rate; NB", RATE_GBM, 8),
        "boost_no_absence": ("as primary without injury status and teammate/opponent availability", {}, 7),
        "quantile_boost": ("direct quantile gradient boosting converted to a pmf", {}, 8)})
    for st, (exp_id, label, mde) in STATUS.items():
        df = pd.concat(acc[st], ignore_index=True)
        models = {k: v for k, v in stat_models.items() if "pmf__" + k in df}
        save(exp_id, f"NBA player {label} distribution (unconditional)", "count", df, "baseline", "minutes_rate_boost",
             models, mde, ["BB-H18"], note,
             ablations=[{"removed": "injury status and teammate availability", "model": "boost_no_absence",
                         "note": "vs minutes_rate_boost"}])
    df = pd.concat(min_acc.values(), ignore_index=True)
    save("BB-E15", "NBA player minutes distribution (unconditional)", "quantile", df, "baseline", "minutes_boost",
         desc({"baseline": ("linear blend of exponentially weighted minutes + empirical residuals", {}, 2),
               "minutes_boost": ("boosted minutes with teammate availability + empirical residuals", MIN_GBM, 7),
               "quantile_boost": ("direct quantile boosting of minutes", {}, 8),
               "boost_no_absence": ("minutes_boost without injury status and teammate availability", {}, 6)}),
         0.10, ["BB-H17", "BB-H18"], note, levels=MIN_LEVELS,
         ablations=[{"removed": "injury status and teammate availability", "model": "boost_no_absence",
                     "note": "vs minutes_boost"}])
    df = pd.concat(joint_acc.values(), ignore_index=True)
    save("BB-E16", "NBA player points+rebounds+assists joint distribution", "count", df, "independent",
         "shared_minutes_gamma",
         desc({"independent": ("independent convolution of the primary marginals", {}, 6),
               "shared_minutes": ("conditionally independent given shared minutes", {}, 7),
               "shared_minutes_gamma": ("shared minutes and shared gamma game factor",
                                        {"shape_by_season": {k: str(v) for k, v in shapes.items()}}, 8),
               "direct_total_nb": ("NB on the total rate over shared minutes", {}, 6)}),
         0.03, ["BB-H19"], note)

    # earlier information cutoffs: participation, minutes, points (baseline and primary)
    rows = []
    for h in (1, 6, 24):
        fh = frames[h]
        for s in range(2019, 2028):
            tr_status = fh[(fh.season >= 2019) & (fh.season < s)]
            te = fh[fh.season == s].reset_index(drop=True)
            pp = (M.p_play(M.fit_pplay(tr_status), te) if s > 2019 else te.q_prior.to_numpy(float))
            mins = minute_models(fh, s)(te)
            rows.append(pd.DataFrame({"h": h, "season": s, "game_id": te.game_id, "athlete_id": te.athlete_id, "team_id": te.team_id,
                                      "p_play": pp, "mhat": mins["gbm"][0], "played": te.played,
                                      "min": te["min"], "mhat_lin": mins["lin"][0]}))
    pd.concat(rows, ignore_index=True).to_parquet(OUT / "research_rows.parquet", index=False)


if __name__ == "__main__":
    main()
