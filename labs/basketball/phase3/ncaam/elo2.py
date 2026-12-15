"""Strong tuned NCAAM baseline: margin-of-victory Elo with conference carry-over, neutral-site handling,
early-season K boost, tunable MOV handling (cap, exponent, offset), and K multiplier for non-conference games.
Same tuning budget and objective as the state-space challenger (tune.py).

  d = r_h - r_a + hca*(1 - f_n*neutral)           p = 1/(1+10^(-d/400))
  update  delta = (k + k0/(gp+1)) * kn^{nonconf} * mult * (y - p),  mult = (min(|m|,cap)+c0)^beta / (7.5 + 0.006 * winner_d)
  season boundary: r <- cbar_conf + carry (r - cbar_conf); new teams start at 1500 - new."""
import numpy as np
import pandas as pd

DEF = dict(k=32.0, k0=0.0, hca=45.0, f_n=0.0, carry=0.6, new=100.0, cap=40.0, beta=0.8, c0=3.0, kn=1.0, conf_shrink=1.0)


def run(g: pd.DataFrame, P: dict = None, until_season: int = None) -> pd.DataFrame:
    P = {**DEF, **(P or {})}
    n = len(g)
    hid, aid, season = g.home_id.to_numpy(), g.away_id.to_numpy(), g.season.to_numpy()
    neutral, done = g.neutral.to_numpy(bool), g.completed.to_numpy(bool)
    margin = g.margin.to_numpy(float)
    nonconf = (g.conf.to_numpy() == 0)
    hconf, aconf = g.home_conference_id.to_numpy(float), g.away_conference_id.to_numpy(float)
    dates = g.date_et.to_numpy()
    r, gp = {}, {}
    diff = np.full(n, np.nan)
    gph, gpa = np.zeros(n), np.zeros(n)
    cur = None
    first = season.min()
    for idx in g.groupby("date_et", sort=True).indices.values():
        s = season[idx[0]]
        if until_season is not None and s > until_season:
            break
        if s != cur:
            cur = s
            members = {}
            for i in np.flatnonzero(season == s):
                if np.isfinite(hconf[i]):
                    members[hid[i]] = hconf[i]
                if np.isfinite(aconf[i]):
                    members[aid[i]] = aconf[i]
            sums = {}
            for t, v in r.items():
                c = members.get(t)
                if c is not None:
                    sums.setdefault(c, []).append(v)
            cm = {c: float(np.mean(v)) for c, v in sums.items()}
            for t in r:
                mean = cm.get(members.get(t), 1500.0)
                r[t] = mean + P["carry"] * (r[t] - mean)
            gp = dict.fromkeys(gp, 0)
        pend = []
        for i in idx:
            for t in (hid[i], aid[i]):
                if t not in r:
                    r[t] = 1500.0 if s == first else 1500.0 - P["new"]
                    gp[t] = 0
            d = r[hid[i]] - r[aid[i]] + (P["hca"] * P["f_n"] if neutral[i] else P["hca"])
            diff[i] = d
            gph[i], gpa[i] = gp[hid[i]], gp[aid[i]]
            if done[i]:
                p = 1 / (1 + 10 ** (-d / 400))
                y = float(margin[i] > 0)
                wd = d if y else -d
                mult = (min(abs(margin[i]), P["cap"]) + P["c0"]) ** P["beta"] / max(7.5 + 0.006 * wd, 1.0)
                kk = (P["k"] + P["k0"] / (min(gp[hid[i]], gp[aid[i]]) + 1)) * (P["kn"] if nonconf[i] else 1.0)
                pend.append((hid[i], aid[i], kk * mult * (y - p)))
        for h, a, dl in pend:
            r[h] += dl
            r[a] -= dl
            gp[h] += 1
            gp[a] += 1
    return pd.DataFrame({"elo": diff, "gp_h": gph, "gp_a": gpa}, index=g.index)
