"""Independent stronger-Elo baseline for TEN-E01/E02: how much of the lab's logistic gain survives?

No lab code is imported; the lab's saved test predictions are only joined for scoring.
`uv run python -m labs.audit.tennis`
"""
import itertools
import re
import unicodedata
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from labs.audit.stats import logloss, cluster_test, show

RO = {"RR": 0, "R128": 1, "R64": 2, "R32": 3, "R16": 4, "QF": 5, "SF": 6, "BR": 7, "3rd/4th": 7, "F": 8}


def norm(name):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z ]", " ", s).split())


def load(tour):
    d = pd.concat([pd.read_csv(f"data/raw/tennis/tmlweb/{tour}_{y}.csv", low_memory=False) for y in range(2000, 2027)])
    d = d.dropna(subset=["winner_name", "loser_name", "score"])
    d = d[~d.score.astype(str).str.contains("W/O|Walk", case=False)].copy()
    d["w"], d["l"] = d.winner_name.map(norm), d.loser_name.map(norm)
    d["date"] = pd.to_datetime(d.tourney_date.astype(int).astype(str), format="%Y%m%d")
    d["ro"] = d["round"].map(RO).fillna(0)
    d = d.drop_duplicates(["tourney_id", "date", "round", "w", "l", "score"])
    d = d.sort_values(["date", "ro", "tourney_id", "match_num"], kind="stable").reset_index(drop=True)
    d["season"] = (d.date + pd.Timedelta(days=7)).dt.year
    return d[d.w != d.l].reset_index(drop=True)


def game_share(score):
    a = b = 0
    for x, y in re.findall(r"(?<!\[)\b(\d+)-(\d+)", str(score)):
        a, b = a + int(x), b + int(y)
    return (a + 1) / (a + b + 2)


def run(d, c, mov, carry_idle):
    """Pre-match (overall, surface) Elo differences for player A = alphabetically first."""
    o, s, n, ns, last = defaultdict(lambda: 1500.0), defaultdict(lambda: 1500.0), defaultdict(int), defaultdict(int), {}
    out = np.zeros((len(d), 3))
    share = np.array([game_share(x) for x in d.score])
    for i, (w, l, surf, date) in enumerate(zip(d.w, d.l, d.surface.astype(str), d.date)):
        for p in (w, l):  # long absences pull a rating toward the entry level
            if p in last and (date - last[p]).days > 90:
                o[p] = 1500 + carry_idle * (o[p] - 1500)
            last[p] = date
        sign = 1.0 if w < l else -1.0
        dv, ds = o[w] - o[l], s[(w, surf)] - s[(l, surf)]
        out[i] = sign * dv, sign * ds, float(w < l)
        m = max(1 + mov * (share[i] - 0.6) * 4, 0.3)
        ev, es = 1 - 1 / (1 + 10 ** (-dv / 400)), 1 - 1 / (1 + 10 ** (-ds / 400))
        o[w] += c * m * ev / (n[w] + 5) ** 0.4
        o[l] -= c * m * ev / (n[l] + 5) ** 0.4
        s[(w, surf)] += c * m * es / (ns[(w, surf)] + 5) ** 0.4
        s[(l, surf)] -= c * m * es / (ns[(l, surf)] + 5) ** 0.4
        n[w] += 1
        n[l] += 1
        ns[(w, surf)] += 1
        ns[(l, surf)] += 1
    return out


def fit(X, y, tr):
    sd = X[tr].std(0)
    sd[sd == 0] = 1
    m = LogisticRegression(fit_intercept=False, C=10.0, max_iter=3000).fit(X[tr] / sd, y[tr])
    return m.predict_proba(X / sd)[:, 1]


def main():
    for tour, eid in (("atp", "TEN-E01"), ("wta", "TEN-E02")):
        d = load(tour)
        bo5 = (d.best_of == 5).to_numpy(float)
        sign = np.where(d.w < d.l, 1.0, -1.0)
        wa = lambda c: d[c].to_numpy(float)
        rank = sign * (np.log(np.nan_to_num(wa("loser_rank"), nan=1500)) - np.log(np.nan_to_num(wa("winner_rank"), nan=1500)))
        pts = sign * (np.log1p(np.nan_to_num(wa("winner_rank_points"))) - np.log1p(np.nan_to_num(wa("loser_rank_points"))))
        age_w, age_l = wa("winner_age"), wa("loser_age")
        curve = np.nan_to_num(sign * ((age_w - 26) ** 2 - (age_l - 26) ** 2) / 10)
        age = np.nan_to_num(sign * (age_w - age_l))
        season = d.season.to_numpy()
        tr = (season >= 2005) & (season <= 2020)
        va = (season >= 2021) & (season <= 2023)
        best = None
        for c, mov, idle in itertools.product((150, 250, 350), (0.0, 0.5, 1.0), (1.0, 0.85)):
            r = run(d, c, mov, idle)
            y = r[:, 2]
            X = np.column_stack([r[:, 0], r[:, 1], r[:, 0] * bo5]) / 173.7
            ll = logloss(y[va], fit(X, y, tr)[va]).mean()
            if best is None or ll < best[0]:
                best = (ll, c, mov, idle, X, y)
        _, c, mov, idle, X, y = best
        fit_mask = (season >= 2005) & (season <= 2023)
        strong = fit(X, y, fit_mask)
        plus = fit(np.column_stack([X, rank, pts]), y, fit_mask)
        plus_age = fit(np.column_stack([X, rank, pts, age, curve]), y, fit_mask)
        ab = [sorted(p) for p in zip(d.w, d.l)]
        key = [f"{t}-{m}-{a}-{b}".replace(" ", "_") for t, m, (a, b) in zip(d.tourney_id, d.match_num, ab)]
        mine = pd.DataFrame({"event_id": key, "y_a": y, "strong": strong, "plus": plus, "plus_age": plus_age,
                             "season": season}).drop_duplicates("event_id")
        lab = pd.read_parquet(f"artifacts/predictions/{eid}.parquet")
        t = lab[lab.split == "test"].merge(mine, on="event_id", suffixes=("", "_a"))
        yy = t.y.to_numpy(float)
        assert (t.y == t.y_a).all()
        print(f"\n{eid} {tour}: joined {len(t)}/{(lab.split == 'test').sum()} test matches; val-chosen K={c} mov={mov} idle={idle}")
        ll = {k: round(float(logloss(yy, t[k].to_numpy(float)).mean()), 4)
              for k in ("p__elo", "p__blend_elo", "p__rank", "strong", "plus", "plus_age", "p__logit", "p__gbm")}
        print("  test log loss", ll)
        cl = t.event_time.astype(str).to_numpy()
        for base in ("p__elo", "strong", "plus", "plus_age"):
            diff = logloss(yy, t.p__logit.to_numpy(float)) - logloss(yy, t[base].to_numpy(float))
            show(f"  lab logit - {base}", cluster_test(diff, cl))
            print("     by season:", pd.Series(diff).groupby(t.season.to_numpy()).mean().round(4).to_dict())
        show("  lab gbm - plus_age", cluster_test(logloss(yy, t.p__gbm) - logloss(yy, t.plus_age), cl))


if __name__ == "__main__":
    main()
