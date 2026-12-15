"""Sequential (strictly pre-game) team ratings shared by NBA and NCAAM.

All games on one calendar date are predicted before any of that date's results update the state."""
import numpy as np
import pandas as pd


def season_groups(g: pd.DataFrame) -> dict:
    """{season: {team: conference id}} from schedule fields (conference membership is known pre-season)."""
    if "home_conference_id" not in g:
        return {}
    x = pd.concat([g[["season", "home_id", "home_conference_id"]].set_axis(["s", "t", "c"], axis=1),
                   g[["season", "away_id", "away_conference_id"]].set_axis(["s", "t", "c"], axis=1)]).dropna()
    return {s: dict(zip(d.t, d.c)) for s, d in x.drop_duplicates(["s", "t"], keep="last").groupby("s")}


def carry_over(r: dict, group: dict, carry: float, base: float) -> None:
    """Shrink every rating toward its conference mean (or `base` when no conference information)."""
    sums = {}
    for t, v in r.items():
        c = group.get(t)
        if c is not None:
            sums.setdefault(c, []).append(v)
    means = {c: float(np.mean(v)) for c, v in sums.items()}
    for t in r:
        mean = means.get(group.get(t), base)
        r[t] = mean + carry * (r[t] - mean)


def elo(g: pd.DataFrame, k: float, hca: float, carry: float, mov: bool = True, new: float = 0.0) -> pd.DataFrame:
    """Returns pre-game elo_diff (incl. home advantage) and pre-game team ratings.

    `new` is how far below 1500 a team first seen after the opening season starts."""
    r = {}
    groups, current = season_groups(g), None
    first = g.season.min()
    n = len(g)
    diff, rh_, ra_ = np.zeros(n), np.zeros(n), np.zeros(n)
    hid, aid, season = g.home_id.to_numpy(), g.away_id.to_numpy(), g.season.to_numpy()
    neutral, done = g.neutral.to_numpy(bool), g.completed.to_numpy(bool)
    margin = (g.home_score - g.away_score).to_numpy(float)
    for idx in g.groupby("date_et", sort=True).indices.values():
        pend = []
        if season[idx[0]] != current:
            current = season[idx[0]]
            carry_over(r, groups.get(current, {}), carry, 1500.0)
        for i in idx:
            for t in (hid[i], aid[i]):
                if t not in r:
                    r[t] = 1500.0 if season[i] == first else 1500.0 - new
            rh, ra = r[hid[i]], r[aid[i]]
            d = rh - ra + (0 if neutral[i] else hca)
            diff[i], rh_[i], ra_[i] = d, rh, ra
            if done[i]:
                p = 1 / (1 + 10 ** (-d / 400))
                y = float(margin[i] > 0)
                m = 1.0
                if mov:
                    winner_diff = d if y else -d
                    m = (abs(margin[i]) + 3) ** 0.8 / max(7.5 + 0.006 * winner_diff, 1.0)
                pend.append((hid[i], aid[i], k * m * (y - p)))
        for h, a, delta in pend:
            r[h] += delta
            r[a] -= delta
    return pd.DataFrame({"elo_diff": diff, "elo_h": rh_, "elo_a": ra_}, index=g.index)


def efficiency(g: pd.DataFrame, lr: float, lr0: float, carry: float, lr_pace: float, lr_lg: float,
               lr_hca: float, mu0: float, pace0: float, hca0: float, regulation: float,
               new: float = 0.0) -> pd.DataFrame:
    """Online opponent-adjusted offence/defence (points per 100 possessions) and pace ratings.

    d = points allowed above average (positive is bad). League efficiency, pace and home advantage are
    themselves tracked online, so home-advantage drift is absorbed."""
    o, d, p, played = {}, {}, {}, {}
    groups, current = season_groups(g), None
    first = g.season.min()
    mu, lp, hca = mu0, pace0, hca0
    n = len(g)
    out = {k: np.zeros(n) for k in ("eff_margin", "eff_total", "eff_pace", "off_h", "off_a", "def_h", "def_a",
                                   "pace_h", "pace_a", "lg_hca", "lg_eff", "lg_pace", "gp_h", "gp_a")}
    hid, aid, season = g.home_id.to_numpy(), g.away_id.to_numpy(), g.season.to_numpy()
    neutral, done = g.neutral.to_numpy(bool), g.completed.to_numpy(bool)
    hs, as_ = g.home_score.to_numpy(float), g.away_score.to_numpy(float)
    poss = g.poss.to_numpy(float)
    periods = g.periods.to_numpy(float) if "periods" in g else np.full(n, np.nan)
    base_periods = 4 if regulation == 48 else 2
    for idx in g.groupby("date_et", sort=True).indices.values():
        pend = []
        if season[idx[0]] != current:
            current = season[idx[0]]
            for rating in (o, d, p):
                carry_over(rating, groups.get(current, {}), carry, 0.0)
            played = dict.fromkeys(played, 0)
        for i in idx:
            h, a = hid[i], aid[i]
            for t in (h, a):
                if t not in o:
                    off = 0.0 if season[i] == first else new
                    o[t], d[t], p[t], played[t] = -off, off, 0.0, 0
            adv = 0.0 if neutral[i] else hca
            eh = mu + o[h] + d[a] + adv / 2
            ea = mu + o[a] + d[h] - adv / 2
            pace = lp + p[h] + p[a]
            for k_, v in (("eff_margin", (eh - ea) * pace / 100), ("eff_total", (eh + ea) * pace / 100),
                          ("eff_pace", pace), ("off_h", o[h]), ("off_a", o[a]), ("def_h", d[h]), ("def_a", d[a]),
                          ("pace_h", p[h]), ("pace_a", p[a]), ("lg_hca", hca), ("lg_eff", mu), ("lg_pace", lp),
                          ("gp_h", played[h]), ("gp_a", played[a])):
                out[k_][i] = v
            if done[i]:
                ot = max(periods[i] - base_periods, 0) if np.isfinite(periods[i]) else 0
                mins = regulation + 5 * ot
                have = np.isfinite(poss[i])
                ps = poss[i] if have else pace * mins / regulation
                err_h = np.clip(100 * hs[i] / ps - eh, -35, 35)
                err_a = np.clip(100 * as_[i] / ps - ea, -35, 35)
                pace_err = ps * regulation / mins - pace if have else 0.0
                pend.append((h, a, err_h, err_a, pace_err, neutral[i]))
        for h, a, eh_, ea_, pe, neu in pend:
            lh, la = lr + lr0 / (played[h] + 4), lr + lr0 / (played[a] + 4)
            o[h] += lh * eh_
            d[h] += lh * ea_
            o[a] += la * ea_
            d[a] += la * eh_
            p[h] += lr_pace * pe
            p[a] += lr_pace * pe
            mu += lr_lg * (eh_ + ea_) / 2
            lp += lr_lg * pe
            if not neu:
                hca += lr_hca * (eh_ - ea_)
            played[h] += 1
            played[a] += 1
    return pd.DataFrame(out, index=g.index)
