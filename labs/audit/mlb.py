"""Independent re-implementation: MLB starting-pitcher gain over team strength (MLB-E01).

No lab code is imported. Retrosheet pitching lines only. `uv run python -m labs.audit.mlb`
Variants: actual starter (assumes announced), and a no-announcement variant (the team's rotation average).
"""
import zipfile
from collections import defaultdict, deque
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from labs.audit.stats import logloss, cluster_test, show


def read(y, name, cols):
    with zipfile.ZipFile(f"data/raw/mlb/retrosheet/{y}csvs.zip") as z, z.open(f"{y}{name}.csv") as f:
        return pd.read_csv(f, usecols=cols, low_memory=False)


def main():
    years = range(2015, 2027)
    g = pd.concat([read(y, "gameinfo", ["gid", "visteam", "hometeam", "date", "number", "vruns", "hruns", "gametype"])
                   .assign(season=y) for y in years])
    g = g[(g.gametype == "regular") & (g.vruns != g.hruns)]
    for c in ("visteam", "hometeam"):
        g[c] = g[c].replace({"OAK": "ATH"})
    p = pd.concat([read(y, "pitching", ["gid", "id", "team", "p_bfp", "p_ipouts", "p_hr", "p_w", "p_hbp", "p_k",
                                        "p_r", "p_gs", "gametype", "stattype"]) for y in years])
    p = p[(p.gametype == "regular") & (p.stattype == "value")].copy()
    p["team"] = p.team.replace({"OAK": "ATH"})
    lines = defaultdict(list)
    for r in p.itertuples():
        nz = lambda v: 0.0 if pd.isna(v) else float(v)
        lines[r.gid].append((r.id, r.team, nz(r.p_bfp), 13 * nz(r.p_hr) + 3 * (nz(r.p_w) + nz(r.p_hbp)) - 2 * nz(r.p_k),
                             nz(r.p_gs) == 1, nz(r.p_r)))
    g = g[g.gid.isin(lines)].sort_values(["date", "number", "gid"]).reset_index(drop=True)

    elo = defaultdict(lambda: 1500.0)
    rd = defaultdict(lambda: deque(maxlen=100))
    apps = defaultdict(lambda: deque(maxlen=30))  # pitcher -> (bf, fip numerator)
    rotation = defaultdict(lambda: deque(maxlen=5))  # team -> last five starters
    lg = deque(maxlen=40000)
    long = defaultdict(list)  # pitcher -> (day, bf, fip numerator, runs)
    rows, season = [], None
    for date, block in g.groupby("date", sort=True):
        if block.season.iloc[0] != season:
            season = block.season.iloc[0]
            for t in list(elo):
                elo[t] = 1500 + 0.65 * (elo[t] - 1500)
        lgf = sum(x[1] for x in lg) / max(sum(x[0] for x in lg), 1)

        def q(pid):
            h = apps[pid]
            bf, num = sum(a for a, _ in h), sum(b for _, b in h)
            return (num + 200 * (lgf + 0.02)) / (bf + 200) - lgf

        day_now = date // 10000 * 365 + (date // 100 % 100) * 30 + date % 100

        def q2(pid, which):
            """Second specification: 365-day half-life over the whole history, FIP or runs allowed per batter."""
            h = long[pid]
            w = [0.5 ** ((day_now - d) / 365) for d, *_ in h]
            bf = sum(wi * x[1] for wi, x in zip(w, h))
            num = sum(wi * x[2 if which == "fip" else 3] for wi, x in zip(w, h))
            prior = lgf + 0.02 if which == "fip" else 0.119
            return (num + 250 * prior) / (bf + 250)

        for x in block.itertuples():
            starters = {t: i for i, t, _, _, gs, _ in lines[x.gid] if gs}
            row = {"gid": x.gid, "elo": (elo[x.hometeam] - elo[x.visteam] + 24) / 100}
            row["rd"] = sum(rd[x.hometeam]) / (len(rd[x.hometeam]) + 20) - sum(rd[x.visteam]) / (len(rd[x.visteam]) + 20)
            row["sp"] = q(starters.get(x.hometeam)) - q(starters.get(x.visteam))
            for w in ("fip", "ra"):
                row["sp2_" + w] = q2(starters.get(x.hometeam), w) - q2(starters.get(x.visteam), w)
            rot = {t: np.mean([q(i) for i in rotation[t]]) if rotation[t] else 0.0 for t in (x.hometeam, x.visteam)}
            row["rot"] = rot[x.hometeam] - rot[x.visteam]
            rows.append(row)
        for x in block.itertuples():
            m = x.hruns - x.vruns
            e = 1 / (1 + 10 ** (-(elo[x.hometeam] - elo[x.visteam] + 24) / 400))
            delta = 3.0 * np.log1p(abs(m)) * ((m > 0) - e)
            elo[x.hometeam] += delta
            elo[x.visteam] -= delta
            rd[x.hometeam].append(m)
            rd[x.visteam].append(-m)
            for pid, t, bf, num, gs, runs in lines[x.gid]:
                apps[pid].append((bf, num))
                day = date // 10000 * 365 + (date // 100 % 100) * 30 + date % 100
                long[pid].append((day, bf, num, runs))
                lg.append((bf, num))
                if gs:
                    rotation[t].append(pid)
    f = g.merge(pd.DataFrame(rows), on="gid")
    y = (f.hruns > f.vruns).to_numpy(float)

    def fit(cols):
        X = f[cols].to_numpy(float)
        tr = f.season.between(2016, 2021).to_numpy()
        sc = StandardScaler().fit(X[tr])
        return LogisticRegression(C=0.3, max_iter=3000).fit(sc.transform(X[tr]), y[tr]).predict_proba(sc.transform(X))[:, 1]

    base = fit(["elo", "rd"])
    for label, cols in (("actual starter over Elo+run differential", ["elo", "rd", "sp"]),
                        ("second starter spec (decayed FIP+RA) over Elo+run diff", ["elo", "rd", "sp2_fip", "sp2_ra"]),
                        ("rotation average (no announcement) over Elo+run diff", ["elo", "rd", "rot"])):
        pr = fit(cols)
        for name, mask in (("test 2024-26", f.season >= 2024), ("val 2022-23", f.season.between(2022, 2023))):
            m = mask.to_numpy()
            d = logloss(y[m], pr[m]) - logloss(y[m], base[m])
            show(f"{label}, {name}", cluster_test(d, f.date.to_numpy()[m]))
            print("     by season:", pd.Series(d).groupby(f.season.to_numpy()[m]).mean().round(5).to_dict())
    elo_only = fit(["elo"])
    pr = fit(["elo", "rd", "sp"])
    m = (f.season >= 2024).to_numpy()
    show("Elo+rd+starter vs Elo only, test", cluster_test(logloss(y[m], pr[m]) - logloss(y[m], elo_only[m]), f.date.to_numpy()[m]))


if __name__ == "__main__":
    main()
