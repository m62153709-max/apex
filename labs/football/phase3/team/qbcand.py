"""P(starting QB) model.  The schedule file's QB field is the ACTUAL starter (post-hoc) for past games and, for future
games, appears carried forward (Phase II audit).  Pre-game we therefore model the starter as a mixture:
  L = last starter of the team, B = most recent different starter before L (returning / backup), R = other (replacement).
  P(L) = sigmoid(w . f);  P(B | change) = b (constant);  P(R | change) = 1-b.
f (carry-forward, info known at schedule time): intercept, L has <=5 career starts, season opener, L's streak >=8,
  L's preceding game was a different QB's (i.e., B started before L less than 3 games ago).
f (report, adds the Friday final injury report for L): Out / Doubtful, Questionable (2012+ only).
Fit by logistic regression on earlier seasons only.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression


def sequences(g):
    """For each game row (chronological) and side: L, B, features, and the actual starter."""
    last, prev, starts, streak = {}, {}, {}, {}
    rows = []
    for i, x in enumerate(g.itertuples()):
        rec = {}
        for side, tm, q in (("home", x.home_team, x.home_qb_id), ("away", x.away_team, x.away_qb_id)):
            L, B = last.get(tm), prev.get(tm)
            rec.update({f"{side}_L": L, f"{side}_B": B, f"{side}_nL": starts.get((tm, L), 0) if L else 0,
                        f"{side}_streak": streak.get(tm, 0), f"{side}_actual": q})
        rows.append(rec)
        if not x.played:
            continue
        for tm, q in ((x.home_team, x.home_qb_id), (x.away_team, x.away_qb_id)):
            if not isinstance(q, str):
                continue
            if last.get(tm) != q:
                prev[tm] = last.get(tm)
                streak[tm] = 0
            last[tm] = q
            streak[tm] = streak.get(tm, 0) + 1
            starts[(tm, q)] = starts.get((tm, q), 0) + 1
    return pd.concat([g[["game_id", "season", "week", "home_team", "away_team", "played"]].reset_index(drop=True),
                      pd.DataFrame(rows)], axis=1)


def design(seq, inj=None, report=False):
    out = []
    for side, tm in (("home", "home_team"), ("away", "away_team")):
        f = pd.DataFrame({"new": (seq[f"{side}_nL"] <= 5).astype(float), "opener": (seq.week == 1).astype(float),
                          "long": (seq[f"{side}_streak"] >= 8).astype(float),
                          "short": (seq[f"{side}_streak"] <= 2).astype(float)})
        if report:
            st = {(r.game_id, r.gsis_id): r.report_status for r in inj.itertuples() if isinstance(r.report_status, str)}
            s = [st.get((gid, q)) for gid, q in zip(seq.game_id, seq[f"{side}_L"])]
            f["out"] = [float(v in ("Out", "Doubtful")) for v in s]
            f["quest"] = [float(v == "Questionable") for v in s]
        out.append(f)
    return out


def fit_predict(seq, inj, train_end, report):
    """Walk-forward weights (fit on seasons <= train_end for every row; train_end is the model's selection end)."""
    has = seq.home_L.notna() & seq.away_L.notna()
    X = pd.concat(design(seq, inj, report), ignore_index=True)
    y = pd.concat([(seq.home_L == seq.home_actual), (seq.away_L == seq.away_actual)], ignore_index=True).astype(float)
    ok = pd.concat([has & seq.played, has & seq.played], ignore_index=True)
    ssn = pd.concat([seq.season, seq.season], ignore_index=True)
    tr = ok & (ssn <= train_end) & (ssn >= (2012 if report else 2003))
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(X[tr], y[tr])
    pL = lr.predict_proba(X)[:, 1]
    n = len(seq)
    # P(B | change) from training rows with a B and a change
    chg = tr & (y == 0)
    isB = pd.concat([(seq.home_B == seq.home_actual), (seq.away_B == seq.away_actual)], ignore_index=True) & chg
    b = float(isB.sum() / max(chg.sum(), 1))
    return pL[:n], pL[n:], b, dict(zip(X.columns, lr.coef_[0].round(3))) | {"b_share": round(b, 3), "intercept": round(float(lr.intercept_[0]), 3)}


def candidates(seq, pLh, pLa, b):
    """List per game of ([(qb, w)], [(qb, w)]); None = replacement-level / unknown QB."""
    def side(L, B, pL):
        if not isinstance(L, str):
            return [(None, 1.0)]
        c = [(L, pL)]
        rest = 1 - pL
        if isinstance(B, str):
            c += [(B, rest * b), (None, rest * (1 - b))]
        else:
            c += [(None, rest)]
        return c
    return [(side(r.home_L, r.home_B, ph), side(r.away_L, r.away_B, pa))
            for r, ph, pa in zip(seq.itertuples(), pLh, pLa)]
