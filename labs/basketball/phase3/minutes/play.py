"""P(player appears). Structured hierarchical logistic.

Observation: y_it ~ Bernoulli(p_it), logit p_it = alpha_{c(it)} + w_c . phi_it, with c = report-status class
(unlisted-unsubmitted, unlisted-submitted, Out, Doubtful, Questionable, Probable, Available). Class-specific slopes
(a mixture of regimes: spell dynamics for Out/Doubtful, coin-flip for Questionable, load management for unlisted).
Player/team random effects enter through empirical-Bayes (beta-binomial) shrunk rates computed chronologically:
   eb_ic = (k_ic + tau * p0_c) / (n_ic + tau)     (player i, class c; posterior mean of Beta(tau p0, tau(1-p0)))
used as logit(eb) features (plug-in random effect, equals the Laplace posterior mode to first order).
Estimation: L2-penalised maximum likelihood (Gaussian prior on slopes, strength 1/C tuned on validation).
Horizon: two-stage  p_h = sum_s T_h(s | report at h, x) * P(play | s, x), T = multinomial logit for the final
status given the earlier report (this is the report-submission / status-revision process)."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

TAU = 6.0
CORE = ["share3", "share10", "miss", "lmiss", "kf", "em2", "last_min", "st_ew", "last_st", "lsince", "season_n",
        "team_gp", "rest", "b2b", "w3", "w7", "g7", "absm", "playoff", "new_team", "home", "vacn", "prev_played", "prev_listed"]
EBF = ["eb_c", "eb_list", "eb_b2b", "eb_team_q"]


def eb_features(f, update=None):
    """Chronological per-player / per-team empirical-Bayes rates. f must be ordered arbitrarily; returns frame aligned."""
    f = f.reset_index(drop=True)
    upd = np.ones(len(f), bool) if update is None else np.asarray(update, bool)   # rows whose outcome may update state (production: completed games only)
    cls = np.where(f.status.to_numpy() == 0, 0, f.status.to_numpy()).astype(int)
    tips = pd.to_datetime(f.tip, utc=True).astype("int64").to_numpy()
    o = np.lexsort((f.game_id.to_numpy(), tips))
    pa, pn, pk = {}, {}, {}
    g_n, g_k = np.ones(6) * 4, np.ones(6) * 3
    tq = {}
    res = np.zeros((len(f), 4)); prev = np.zeros((len(f), 2)); allc = np.zeros((len(f), 6))
    aid, tid, pl = f.athlete_id.to_numpy(), f.team_id.to_numpy(), f.played.to_numpy()
    b2b = f.b2b.to_numpy() == 1
    last = {}
    # process in tip order; group by tip so concurrent games do not see each other's outcomes (strict past)
    i = 0
    n = len(o)
    while i < n:
        j = i
        while j < n and tips[o[j]] == tips[o[i]]:
            j += 1
        blk = o[i:j]
        for r in blk:
            a, c = aid[r], cls[r]
            p0 = g_k[c] / g_n[c]
            nn, kk = pn.get((a, c), 0.0), pk.get((a, c), 0.0)
            res[r, 0] = (kk + TAU * p0) / (nn + TAU)
            for cc in range(6):
                allc[r, cc] = (pk.get((a, cc), 0.0) + TAU * g_k[cc] / g_n[cc]) / (pn.get((a, cc), 0.0) + TAU)
            nl = pn.get((a, "L"), 0.0); kl = pk.get((a, "L"), 0.0)
            pl0 = g_k[2:5].sum() / g_n[2:5].sum()
            res[r, 1] = (kl + TAU * pl0) / (nl + TAU)
            nb, kb = pn.get((a, "B"), 0.0), pk.get((a, "B"), 0.0)
            res[r, 2] = (kb + TAU * 0.9) / (nb + TAU) if b2b[r] else 0.9
            tn, tk = tq.get(tid[r], (0.0, 0.0))
            res[r, 3] = (tk + 20 * 0.5) / (tn + 20)
            pv = last.get(a)
            prev[r] = pv if pv is not None else (1, 0)
        for r in blk:
            if not upd[r]:
                continue
            a, c = aid[r], cls[r]
            y = float(pl[r])
            pn[(a, c)] = pn.get((a, c), 0.0) + 1; pk[(a, c)] = pk.get((a, c), 0.0) + y
            g_n[c] += 1; g_k[c] += y
            if 2 <= c <= 4:
                pn[(a, "L")] = pn.get((a, "L"), 0.0) + 1; pk[(a, "L")] = pk.get((a, "L"), 0.0) + y
                tn, tk = tq.get(tid[r], (0.0, 0.0)); tq[tid[r]] = (tn + 1, tk + y)
            if b2b[r] and c in (0, 5):
                pn[(a, "B")] = pn.get((a, "B"), 0.0) + 1; pk[(a, "B")] = pk.get((a, "B"), 0.0) + y
            last[a] = (y, float(2 <= c <= 4))
        i = j
    out = pd.DataFrame(res, columns=EBF, index=f.index)
    out["prev_played"], out["prev_listed"] = prev[:, 0], prev[:, 1]
    for cc in range(6):
        out[f"eb_c{cc}"] = allc[:, cc]
    return out


def design(f, e):
    """Class-interacted design matrix; every column standardised by fixed scales (no fitting)."""
    lg = lambda p: np.log(np.clip(p, 0.01, 0.99) / (1 - np.clip(p, 0.01, 0.99)))
    base = pd.DataFrame({
        "share3": f.share3, "share10": f.share10, "miss": np.minimum(f.miss, 10) / 5, "lmiss": np.log1p(f.miss) / 2,
        "kf": f.kf_m / 20, "em2": f.em2 / 20, "last_min": f.last_min / 20, "st_ew": f.st_ew, "last_st": f.last_st,
        "lsince": np.log1p(np.minimum(f.days_since, 400)) / 3, "season_n": f.season_n / 40, "team_gp": f.team_gp / 82,
        "rest": np.minimum(f.rest, 4) / 2, "b2b": f.b2b, "w3": f.w3 / 40, "w7": f.w7 / 100, "g7": f.g7 / 3,
        "absm": f.absm / 8, "playoff": f.playoff, "new_team": f.new_team, "home": f.home,
        "vacn": f.vac / 100, "prev_played": e.prev_played, "prev_listed": e.prev_listed,
        "eb_c": lg(e.eb_c) / 2, "eb_list": lg(e.eb_list) / 2, "eb_b2b": lg(e.eb_b2b) / 2, "eb_team_q": lg(e.eb_team_q) / 2})
    cls = np.where(f.status == 0, np.where(f.submitted == 1, 1, 0), f.status + 1).astype(int)   # 0..6
    cols = []
    for c in range(7):
        m = (cls == c).astype(float)
        cols.append(pd.DataFrame({f"c{c}": m}, index=f.index))
        cols.append(base.mul(m, axis=0).add_prefix(f"c{c}_"))
    X = pd.concat(cols + [base], axis=1)
    return X.to_numpy(np.float32), cls


class PlayModel:
    def __init__(self, C=0.3):
        self.C = C

    def fit(self, X, y):
        self.m = LogisticRegression(C=self.C, max_iter=500, solver="lbfgs").fit(X, y)
        return self

    def predict(self, X):
        return self.m.predict_proba(X)[:, 1]


def two_stage_status(f1, fh):
    """Report-at-h information aligned to the h=1 population: status class at h (0 unlisted), submitted at h."""
    k = ["game_id", "athlete_id"]
    s = fh[k + ["status"]].drop_duplicates(k).rename(columns={"status": "status_h"})
    sub = fh.groupby(["game_id", "team_id"]).submitted.max().rename("submitted_h").reset_index()
    m = f1[k + ["team_id"]].merge(s, on=k, how="left").merge(sub, on=["game_id", "team_id"], how="left")
    return m.status_h.fillna(0).to_numpy(int), m.submitted_h.fillna(0).to_numpy(int)


XCOLS = None


def xgb_frame(f, e, status=None, submitted=None):
    """Feature matrix for the boosted participation learner with hierarchical (EB) features. `status`/`submitted`
    override the report information (used for horizon models and for the hypothetical-final-status mixture)."""
    from labs.basketball.phase2 import models as M
    st = f.status.to_numpy(int) if status is None else np.asarray(status, int)
    sub = f.submitted.to_numpy(int) if submitted is None else np.asarray(submitted, int)
    X = f[[c for c in M.PPLAY if c not in M.STATUS_ONEHOT + ["submitted"]] + ["b2b", "w3", "w7", "g7", "kf_m", "kf_P", "absm", "vac", "newvac", "opp_vac"]].copy()
    for i in range(1, 6):
        X[f"st{i}"] = (st == i).astype(np.int8)
    X["submitted"] = sub
    ebc = e[[f"eb_c{c}" for c in range(6)]].to_numpy()
    X["eb_c"] = ebc[np.arange(len(f)), st]
    for c in ("eb_list", "eb_b2b", "eb_team_q", "prev_played", "prev_listed"):
        X[c] = e[c].to_numpy()
    return X
