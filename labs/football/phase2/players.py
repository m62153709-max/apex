"""NFL-E12..E21: player distributions, participation and QB-receiver dependence.

uv run python -m labs.football.phase2.players
Baseline tuning and model choice use validation (2018-2021) only; every season is fit on earlier seasons.
"""
import itertools
import json
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal, nbinom, norm, poisson
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from apex import SEED, experiment, metrics as M
from labs.football.phase2 import common as C
from labs.football.phase2.table import HL, STATS, SHARES, TEAMV, build_table

warnings.filterwarnings("ignore", category=FutureWarning)
HERE = Path(__file__).resolve().parent
RUN = "uv run python -m labs.football.phase2.players"
Q = np.array(C.QS)
SEASONS = list(range(2016, 2027))       # 2016-17 are warm-up for the dependence model only
CACHE = C.CACHE / "player_models.pkl"

# stat: (experiment, title, hypothesis, opportunity stat, share column, team volume, population, rate?)
SPEC = {
    "pass_yds": ("NFL-E12", "QB passing yards", "NFL-H18", "pass_att", "att_share", "pass_att", "pass", True),
    "rush_yds": ("NFL-E13", "Rushing yards", "NFL-H19", "carries", "car_share", "carries", "rush", True),
    "rec_yds": ("NFL-E14", "Receiving yards", "NFL-H20", "targets", "tgt_share", "targets", "rec", True),
    "rec": ("NFL-E15", "Receptions", "NFL-H21", "targets", "tgt_share", "targets", "rec", True),
    "targets": ("NFL-E16", "Workload: targets", "NFL-H22", "targets", "tgt_share", "targets", "rec", False),
    "carries": ("NFL-E17", "Workload: carries", "NFL-H22", "carries", "car_share", "carries", "rush", False),
    "pass_att": ("NFL-E18", "Workload: pass attempts", "NFL-H22", "pass_att", "att_share", "pass_att", "pass", False),
    "snaps": ("NFL-E19", "Workload: offensive snaps", "NFL-H22", "snaps", "snap_pct", "snaps", "snaps", False),
}
CTX = ["margin", "home", "dome", "wind", "cold", "team_pts", "opp_pts", "st_q", "pr_dnp", "pr_lim", "pr_full", "report",
       "frac4", "pct4", "pct_last", "played_last", "n_games", "days_off", "depth", "depth_ok", "vac_tgt", "vac_car",
       "qb_out", "new_season", "is_QB", "is_RB", "is_WR", "is_TE",
       *[f"{s}_{k}" for s in ("team", "opp") for k in TEAMV]]
PART = CTX + ["st_out", "st_doubt", "was_qb", *[f"{s}_{h}" for s in ("snaps", "snap_pct", "car_share", "tgt_share")
                                             for h in HL]]
INJ = ["st_out", "st_doubt", "st_q", "pr_dnp", "pr_lim", "pr_full", "report", "vac_tgt", "vac_car", "qb_out", "depth_ok"]
BASE_LOGIT = ["frac4", "pct4", "pct_last", "played_last", "st_out", "st_doubt", "st_q", "report", "new_season"]


def population(t, pop):
    """Pre-game eligibility (never uses whether the player plays in this game)."""
    ok = t.added == 0
    if pop == "pass":
        return t.listed_qb == 1
    if pop == "rush":
        return ok & (t.carries_4 >= 1)
    if pop == "rec":
        return ok & (t.targets_4 >= 1) & (t.pos != "QB")
    return ok


def rate_prior(t, stat):
    opp = SPEC[stat][3]
    if not SPEC[stat][7]:
        return {}               # workload targets need no efficiency prior
    d = t[(t.season <= 2017) & (t.season >= 2013) & (t.played == 1)]
    g = d.groupby("pos")[[f"y_{stat}", f"y_{opp}"]].sum()
    return {p: float(r[f"y_{stat}"] / max(r[f"y_{opp}"], 1)) for p, r in g.iterrows()}


def base_mean(t, stat, cfg, priors):
    """Shrunk rate x expected opportunities: the tuned simple model."""
    _, _, _, opp, share, team, _, rate = SPEC[stat]
    h = cfg["hl"]
    vol = t[f"{opp}_{h}"] if cfg["form"] == "raw" else t[f"{share}_{h}"] * t[f"team_{team}"]
    if not rate:
        return vol.to_numpy(float), vol.to_numpy(float), np.ones(len(t))
    prior = t.pos.map(priors).fillna(np.mean(list(priors.values()))).to_numpy(float)
    r = (t[f"dec_{stat}"].to_numpy() + cfg["k"] * prior) / (t[f"dec_{opp}"].to_numpy() + cfg["k"])
    return vol.to_numpy(float) * r, vol.to_numpy(float), r


def fit_bins(mu, y, pos, bypos):
    """Empirical conditional quantiles of y given the baseline mean (and position when it has enough rows)."""
    def table(m, v):
        order = np.argsort(m)
        chunks = np.array_split(order, int(np.clip(len(order) // 200, 3, 30)))
        x = np.array([np.median(m[c]) for c in chunks])
        q = np.stack([np.quantile(v[c], Q) for c in chunks])
        x, i = np.unique(x, return_index=True)
        return x, q[i]
    out = {None: table(mu, y)}
    if bypos:
        for p in np.unique(pos):
            if (pos == p).sum() >= 1000:
                out[p] = table(mu[pos == p], y[pos == p])
    return out


def pred_bins(tables, mu, pos):
    out = np.empty((len(mu), len(Q)))
    for p in np.unique(pos):
        m = pos == p
        x, q = tables.get(p, tables[None])
        out[m] = np.stack([np.interp(mu[m], x, q[:, j]) for j in range(len(Q))], axis=1)
    return np.maximum.accumulate(out, axis=1)


def crps(y, q):
    return M.quantile_crps_each(y, q, Q)


def tune_baseline(t, stat):
    d = t[population(t, SPEC[stat][6]) & (t.played == 1) & (t.season >= 2013) & (t.season <= max(C.VAL))]
    y, pos, season = d[f"y_{stat}"].to_numpy(float), d.pos.to_numpy(str), d.season.to_numpy()
    priors = rate_prior(t, stat)
    ks = [20, 60, 150, 400] if SPEC[stat][7] else [0]
    res = []
    for hl, form, k, bypos in itertools.product(HL, ("raw", "share"), ks, (False, True)):
        cfg = {"hl": hl, "form": form, "k": k, "bypos": bypos}
        mu = base_mean(d, stat, cfg, priors)[0]
        loss = []
        for s in C.VAL:
            tr, te = season < s, season == s
            loss.append(crps(y[te], pred_bins(fit_bins(mu[tr], y[tr], pos[tr], bypos), mu[te], pos[te])))
        res.append((float(np.concatenate(loss).mean()), hl, form, k, bypos))
    best = min(res)
    return {"hl": best[1], "form": best[2], "k": best[3], "bypos": best[4], "val_crps": best[0]}


def features(stat):
    _, _, _, opp, share, *_ = SPEC[stat]
    cols = [f"{c}_{h}" for c in dict.fromkeys([stat, opp, share, "snap_pct"]) for h in HL]
    cols += [f"last_{c}" for c in dict.fromkeys([stat, opp]) if c != "snaps"]
    return CTX + cols + ["mu_base", "vol_hat", "rate_hat"]


def augment(t, stat, cfg, priors):
    mu, vol, rate = base_mean(t, stat, cfg, priors)
    return t.assign(mu_base=mu, vol_hat=vol, rate_hat=rate)


def qgb(depth):
    return XGBRegressor(objective="reg:quantileerror", quantile_alpha=Q, n_estimators=250, max_depth=depth,
                        learning_rate=0.04, subsample=0.8, colsample_bytree=0.8, min_child_weight=30,
                        tree_method="hist", n_jobs=2, random_state=SEED)


def fit(tr, stat, cfg, priors, depth):
    """tr: conditional-on-playing training rows."""
    _, _, _, opp, _, _, _, rate = SPEC[stat]
    tr = augment(tr, stat, cfg, priors)
    X = tr[features(stat)].to_numpy(np.float32)
    y = tr[f"y_{stat}"].to_numpy(float)
    b = {"stat": stat, "cfg": cfg, "priors": priors,
         "bins": fit_bins(tr.mu_base.to_numpy(), y, tr.pos.to_numpy(str), cfg["bypos"])}
    b["qgb"] = qgb(depth).fit(X, y)
    n = tr[f"y_{opp}"].to_numpy(float)
    count = XGBRegressor(objective="count:poisson", n_estimators=250, max_depth=3, learning_rate=0.03,
                         min_child_weight=30, subsample=0.8, n_jobs=2, random_state=SEED).fit(X, n)
    m = count.predict(X)
    excess = float(np.sum((n - m) ** 2 - m))
    b["count"], b["nb_r"] = count, float(np.clip(np.sum(m ** 2) / excess, 0.5, 1e4)) if excess > 0 else 1e4
    if not rate:
        return b
    has = n > 0
    sc = StandardScaler().fit(X[has])
    Z = sc.transform(X[has])
    ridge = lambda target: Ridge(alpha=100.0).fit(Z, target, sample_weight=n[has])
    b["sc"] = sc
    if stat in ("rec", "rec_yds"):
        k = tr.y_rec.to_numpy(float)
        b["catch"] = ridge(k[has] / n[has])
    if stat != "rec":
        b["eff"] = ridge(y[has] / n[has])
        e = b["eff"].predict(Z)
        if stat == "rec_yds":
            p = np.clip(b["catch"].predict(Z), 0.2, 0.95)
            ypr = np.clip(e / p, 3, 25)
            kk = k[has]
            b["shape"] = float(np.sum(kk * ypr ** 2) / np.sum((y[has] - kk * ypr) ** 2))
        else:
            b["var"] = float(np.mean((y[has] - n[has] * e) ** 2 / n[has]))
    return b


def simulate(b, X, rng, draws=4000):
    """Workload-then-efficiency: opportunities ~ NegBin(model mean); yards given opportunities."""
    stat, r = b["stat"], b["nb_r"]
    m = np.clip(b["count"].predict(X), 0.05, None)
    if not SPEC[stat][7]:
        dist = (poisson(m[:, None]) if r >= 1e4 else nbinom(r, (r / (r + m))[:, None]))
        return dist.ppf(Q[None, :])
    out = np.empty((len(X), len(Q)))
    Z = b["sc"].transform(X)
    for i in range(0, len(X), 2000):
        s = slice(i, i + 2000)
        size = (len(m[s]), draws)
        n = rng.poisson(m[s][:, None] * rng.gamma(r, 1 / r, size))
        if stat in ("rec", "rec_yds"):
            p = np.clip(b["catch"].predict(Z[s]), 0.2, 0.95)
            k = rng.binomial(n, p[:, None])
            if stat == "rec":
                v = k
            else:
                ypr = np.clip(b["eff"].predict(Z[s]) / p, 3, 25)[:, None]
                v = np.where(k > 0, rng.gamma(np.maximum(k, 1) * b["shape"], ypr / b["shape"]), 0.0)
        else:
            shift = 2.0 if stat == "rush_yds" else 0.0
            mean = np.clip(b["eff"].predict(Z[s]), 1.0 if stat == "rush_yds" else 4.0, None)[:, None] + shift
            v = np.where(n > 0, rng.gamma(np.maximum(n, 1) * mean ** 2 / b["var"], b["var"] / mean) - n * shift, 0.0)
        out[s] = np.quantile(np.round(v), Q, axis=1).T
    return out


def predict(b, t, which=("baseline", "qgb", "mc", "blend")):
    stat = b["stat"]
    t = augment(t, stat, b["cfg"], b["priors"])
    X = t[features(stat)].to_numpy(np.float32)
    out = {"baseline": pred_bins(b["bins"], t.mu_base.to_numpy(), t.pos.to_numpy(str))}
    if "qgb" in which or "blend" in which:
        out["qgb"] = np.maximum.accumulate(np.sort(b["qgb"].predict(X), axis=1), axis=1).astype(float)
    if "mc" in which or "blend" in which:
        out["mc"] = simulate(b, X, np.random.default_rng(SEED))
    if "blend" in which:
        out["blend"] = (out["qgb"] + out["mc"]) / 2
    return {k: out[k] for k in which}


def qmean(q):
    """Mean implied by the nine quantiles (piecewise integration of the quantile function)."""
    edges = np.concatenate([[0.0], (Q[1:] + Q[:-1]) / 2, [1.0]])
    return q @ np.diff(edges)


def mixture(q, p_play):
    """Unconditional quantiles: mass 1-p at zero, conditional distribution otherwise."""
    out = np.zeros_like(q)
    for i, (row, p) in enumerate(zip(q, p_play)):
        a = (Q - (1 - p)) / max(p, 1e-6)
        out[i] = np.where(Q > 1 - p, np.interp(a, Q, row), 0.0)
    return np.maximum.accumulate(out, axis=1)


# ------------------------------------------------------------------ participation
def pclf():
    return XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                         min_child_weight=20, reg_lambda=3, n_jobs=2, random_state=SEED, eval_metric="logloss")


def fit_part(tr):
    y = tr.played.to_numpy(int)
    return {"full": pclf().fit(tr[PART].to_numpy(np.float32), y),
            "noreport": pclf().fit(tr[[c for c in PART if c not in INJ]].to_numpy(np.float32), y),
            "baseline": LogisticRegression(C=1.0, max_iter=5000).fit(tr[BASE_LOGIT].to_numpy(float), y)}


def predict_part(b, t):
    return {"baseline": b["baseline"].predict_proba(t[BASE_LOGIT].to_numpy(float))[:, 1],
            "xgb_full": b["full"].predict_proba(t[PART].to_numpy(np.float32))[:, 1],
            "xgb_noreport": b["noreport"].predict_proba(t[[c for c in PART if c not in INJ]].to_numpy(np.float32))[:, 1]}


# ------------------------------------------------------------------ experiments
def status_of(mean, hi, effect):
    return "Rejected" if mean >= 0 else "Preliminary" if hi < 0 and mean <= -abs(effect) else "Inconclusive"


def save(eid, title, hyp, task, f, base, prim, effect, models, extra, weak, nxt, loss, ablations=None):
    t = f[f.split == "test"]
    day = t.event_time.astype(str).str[:10].to_numpy()
    c = M.paired_bootstrap(loss(t, prim) - loss(t, base), day)
    st = status_of(c["mean"], c["ci95"][1], effect)
    meta = {"id": eid, "agent": "football", "sport": "nfl", "phase": 2, "title": title, "hypothesis_ids": [hyp],
            "task": task,
            "dataset": {"sources": ["nflverse stats_player", "nflverse snap_counts", "nflverse injuries",
                                    "nflverse schedules/games.csv", "nflverse players"],
                        "n_train": int(f.attrs["n_train"]), "n_val": int((f.split == "val").sum()), "n_test": len(t),
                        "train_period": "2013-2017 (walk-forward)", "val_period": "2018-2021",
                        "test_period": "2022-2026 (seasons previously seen by the lab for some targets)"},
            "models": models, "baseline": base, "primary": prim, "status": st,
            "interpretation": (f"Test loss difference {prim} minus {base}: {c['mean']:+.4f} "
                               f"[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}], n={c['n']}; minimum effect {-abs(effect):+.4f}. "
                               f"{extra}"),
            "weaknesses": weak, "next_action": nxt, "run_command": RUN}
    if task == "quantile":
        meta["quantile_levels"] = C.QS
    if ablations:
        meta["ablations"] = ablations
    experiment.save(meta, f)
    print(eid, st, meta["interpretation"], flush=True)


def m(desc, params=None, complexity="low"):
    return {"description": desc, "params": params or {}, "complexity": complexity}


WEAK = ("Candidates exclude new arrivals with no snap for the team in its last four games. Weather is observed, not "
        "forecast. 2025-26 injury rows have no timestamp. Stats are conditional on playing; participation is modelled "
        "separately. Quantile-based CRPS (nine levels). Test seasons were partly seen in Phase I.")


def main():
    t = build_table()
    t = t[t.season >= 2013].reset_index(drop=True)
    print("rows", len(t), flush=True)
    played = t.played == 1

    # ---- participation (E20) first: its probabilities feed the unconditional analysis
    pop = population(t, "snaps")
    P = {k: np.full(len(t), np.nan) for k in ("baseline", "xgb_full", "xgb_noreport")}
    for s in SEASONS:
        b = fit_part(t[pop & (t.season < s)])
        te = (t.season == s).to_numpy()
        for k, v in predict_part(b, t[te]).items():
            P[k][te] = v
    prod = {"part": b}          # last fit: seasons < 2026
    keep = pop & t.season.isin(C.VAL + C.TEST)
    f = pd.DataFrame({"event_id": t.event_id, "event_time": t.date, "season": t.season,
                      "split": np.where(t.season.isin(C.VAL), "val", "test"), "y": t.played,
                      **{f"p__{k}": v for k, v in P.items()}, "group__pos": t.pos})[keep].reset_index(drop=True)
    f.attrs["n_train"] = int((pop & (t.season <= 2017)).sum())
    ll = lambda d, n: M.log_loss_each(d.y, d["p__" + n])
    tt = f[f.split == "test"]
    abl = M.paired_bootstrap(ll(tt, "xgb_full") - ll(tt, "xgb_noreport"), tt.event_time.astype(str).to_numpy())
    save("NFL-E20", "Participation probability p(play)", "NFL-H23", "binary", f, "baseline", "xgb_full", 0.005,
         {"baseline": m("logistic on recent games/snap share and report status"),
          "xgb_full": m("xgboost on roles, depth, report and practice status", complexity="medium"),
          "xgb_noreport": m("xgboost without injury-report features (early-week forecasts)", complexity="medium")},
         f"Report features: xgb_full minus xgb_noreport {abl['mean']:+.4f} [{abl['ci95'][0]:+.4f},{abl['ci95'][1]:+.4f}].",
         WEAK, "Archive practice reports with retrieval times.", ll,
         ablations=[{"removed": "injury report", "model": "xgb_noreport", "note": "compare with xgb_full"}])

    # ---- distributions
    config, keep_preds = {}, {}
    for stat, (eid, title, hyp, opp, share, team, popname, rate) in SPEC.items():
        cfg = tune_baseline(t, stat)
        priors = rate_prior(t, stat)
        pop = population(t, popname)
        cond = pop & played
        # tree depth: one fit on <=2017, scored on validation
        a = augment(t[cond & (t.season <= max(C.VAL))], stat, cfg, priors)
        tr, va = a[a.season <= 2017], a[a.season.isin(C.VAL)]
        cols = features(stat)
        depth = min((crps(va[f"y_{stat}"].to_numpy(float), np.sort(qgb(dp).fit(
            tr[cols].to_numpy(np.float32), tr[f"y_{stat}"]).predict(va[cols].to_numpy(np.float32)), axis=1)).mean(), dp)
            for dp in (3, 5))[1]
        names = ("baseline", "qgb", "mc", "blend")
        preds = {n: np.full((len(t), len(Q)), np.nan) for n in names}
        for s in SEASONS:
            b = fit(t[cond & (t.season < s)], stat, cfg, priors, depth)
            te = (pop & (t.season == s)).to_numpy()
            if te.any():
                for n, v in predict(b, t[te]).items():
                    preds[n][te] = v
        y = t[f"y_{stat}"].to_numpy(float)
        val = (cond & t.season.isin(C.VAL)).to_numpy()
        vloss = {n: float(crps(y[val], preds[n][val]).mean()) for n in names}
        prim = min(("qgb", "mc", "blend"), key=vloss.get)
        prod[stat] = {**b, "primary": prim}
        config[stat] = {"baseline": cfg, "depth": depth, "val_crps": vloss, "primary": prim}
        keep_preds[stat] = (preds[prim], preds["baseline"])

        keep = (cond & t.season.isin(C.VAL + C.TEST)).to_numpy()
        f = pd.DataFrame({"event_id": t.event_id[keep], "event_time": t.date[keep], "season": t.season[keep],
                          "split": np.where(t.season[keep].isin(C.VAL), "val", "test"), "y": y[keep],
                          "group__pos": t.pos[keep]}).reset_index(drop=True)
        for n in names:
            f["q__" + n] = list(np.round(preds[n][keep], 2))
        f.attrs["n_train"] = int((cond & (t.season <= 2017)).sum())
        loss = lambda d, n: crps(d.y.to_numpy(float), np.stack(d["q__" + n].to_numpy()))
        tt = f[f.split == "test"]
        base_loss = float(loss(tt, "baseline").mean())
        cov = {n: [float(np.mean((tt.y >= np.stack(tt["q__" + n])[:, lo]) & (tt.y <= np.stack(tt["q__" + n])[:, 8 - lo])))
                   for lo in (3, 2)] for n in ("baseline", prim)}
        extra = (f"Test CRPS baseline {base_loss:.3f}, {prim} {loss(tt, prim).mean():.3f}. 50%/80% coverage baseline "
                 f"{cov['baseline'][0]:.3f}/{cov['baseline'][1]:.3f}, {prim} {cov[prim][0]:.3f}/{cov[prim][1]:.3f}.")
        # unconditional: every eligible player, including those who then do not play
        u = (pop & (t.season >= 2022) & (t.added == 0)).to_numpy()
        if popname != "pass":
            pp = P["xgb_full"][u]
            lu = {n: crps(y[u], mixture(preds[n][u], pp)) for n in ("baseline", prim)}
            cu = M.paired_bootstrap(lu[prim] - lu["baseline"], t.date[u].astype(str).to_numpy())
            extra += (f" Unconditional (p_play mixture, n={cu['n']}): CRPS {lu['baseline'].mean():.3f} -> "
                      f"{lu[prim].mean():.3f}, difference {cu['mean']:+.4f} [{cu['ci95'][0]:+.4f},{cu['ci95'][1]:+.4f}].")
        save(eid, f"{title}: full distribution given playing", hyp, "quantile", f, "baseline", prim, 0.01 * base_loss,
             {"baseline": m("tuned shrunk rate x expected opportunities with empirical conditional quantiles", cfg),
              "qgb": m("quantile xgboost", {"max_depth": depth, "n_estimators": 250}, "high"),
              "mc": m("negative-binomial workload model, then efficiency (Monte Carlo)", {}, "medium"),
              "blend": m("average of qgb and mc quantiles", {}, "high")},
             extra, WEAK + (" Population is the announced (schedule-file) starter." if popname == "pass" else ""),
             "Add forecast weather, coverage and pass-rate-over-expected features.", loss)

    rho = dependence(t, keep_preds)
    prod["rho"] = rho
    C.CACHE.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(prod))
    (HERE / "players_config.json").write_text(json.dumps({"stats": config, "rho": rho}, indent=1))


def dependence(t, preds):
    """E21: P(QB passing yards and his top receiver's yards both exceed their median forecasts)."""
    med = len(Q) // 2
    qb = t[(t.listed_qb == 1) & (t.played == 1)]
    rc = t[population(t, "rec") & (t.played == 1)].sort_values("tgt_share_4", ascending=False)
    rc = rc.drop_duplicates(["game_id", "team"])
    pair = qb[["game_id", "team", "season", "date"]].assign(i=qb.index).merge(
        rc[["game_id", "team"]].assign(j=rc.index), on=["game_id", "team"])
    q1, q2 = preds["pass_yds"][0][pair.i], preds["rec_yds"][0][pair.j]
    ok = np.isfinite(q1).all(1) & np.isfinite(q2).all(1)
    pair, q1, q2 = pair[ok].reset_index(drop=True), q1[ok], q2[ok]
    y1, y2 = t.y_pass_yds.to_numpy()[pair.i], t.y_rec_yds.to_numpy()[pair.j]
    a1, a2 = y1 > q1[:, med], y2 > q2[:, med]
    z = lambda y, q: norm.ppf(np.clip([np.interp(v, r, Q, left=0.015, right=0.985) for v, r in zip(y, q)], 0.01, 0.99))
    z1, z2 = z(y1, q1), z(y2, q2)
    pi, pc, rhos = np.full(len(pair), np.nan), np.full(len(pair), np.nan), {}
    for s in C.VAL + C.TEST:
        tr, te = (pair.season < s).to_numpy(), (pair.season == s).to_numpy()
        r = float(np.corrcoef(z1[tr], z2[tr])[0, 1])
        u, v = float(a1[tr].mean()), float(a2[tr].mean())
        pi[te] = u * v
        h, k = norm.ppf(1 - u), norm.ppf(1 - v)
        # upper orthant of a bivariate normal
        pc[te] = 1 - norm.cdf(h) - norm.cdf(k) + multivariate_normal([0, 0], [[1, r], [r, 1]]).cdf([h, k])
        rhos[s] = r
    keep = pair.season.isin(C.VAL + C.TEST).to_numpy()
    f = pd.DataFrame({"event_id": t.game_id.to_numpy()[pair.i] + ":" + pair.team, "event_time": pair.date,
                      "season": pair.season, "split": np.where(pair.season.isin(C.VAL), "val", "test"),
                      "y": (a1 & a2).astype(float), "p__independent": pi, "p__copula": pc})[keep].reset_index(drop=True)
    f.attrs["n_train"] = int((pair.season <= 2017).sum())
    save("NFL-E21", "Correlated QB-receiver outcomes: joint exceedance", "NFL-H24", "binary", f, "independent", "copula",
         0.003, {"independent": m("product of marginal exceedance rates"),
                 "copula": m("Gaussian copula, correlation from earlier seasons")},
         f"Correlation of normal scores used for {max(C.TEST)}: {rhos[max(C.TEST)]:.3f}.",
         "Single pair per team (top recent-target receiver) and one joint event; marginals are the E12/E14 forecasts.",
         "Model full joint team passing outcomes.", lambda d, n: M.log_loss_each(d.y, d["p__" + n]))
    return rhos[max(C.TEST)]


def fit_production():
    """Rebuild the cached prospective models (seasons < 2026) from the frozen players_config.json."""
    cfg = json.loads((HERE / "players_config.json").read_text())
    t = build_table()
    t = t[t.season >= 2013].reset_index(drop=True)
    past = t.season < 2026
    prod = {"part": fit_part(t[population(t, "snaps") & past]), "rho": cfg["rho"]}
    for stat, c in cfg["stats"].items():
        cond = population(t, SPEC[stat][6]) & (t.played == 1) & past
        prod[stat] = {**fit(t[cond], stat, c["baseline"], rate_prior(t, stat), c["depth"]), "primary": c["primary"]}
    C.CACHE.mkdir(parents=True, exist_ok=True)
    CACHE.write_bytes(pickle.dumps(prod))
    return prod


if __name__ == "__main__":
    main()
