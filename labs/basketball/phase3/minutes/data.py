"""Phase III minutes workstream: data layer. Reuses the Phase II research frames (read-only) and adds
(a) per-player Kalman role state, (b) workload/fatigue features, (c) horizon-aligned report status.
All features at a row use only games with tip strictly before the row's tip."""
import numpy as np
import pandas as pd

from apex import PROCESSED
from labs.basketball.phase2 import research as R

P3 = PROCESSED / "basketball_p3" / "minutes"
P3.mkdir(parents=True, exist_ok=True)
SEASONS_VAL, SEASONS_TEST = R.SEASONS_VAL, R.SEASONS_TEST


def player_log():
    """Minimal player-game log (cached): game_id, athlete_id, team_id, minutes, starter, tip, date ordinal."""
    path = P3 / "player_log.parquet"
    if path.exists():
        return pd.read_parquet(path)
    g, p, _ = R.base_data()
    p = p.merge(g[["game_id", "tip", "date_et"]], on="game_id")
    p["day"] = pd.to_datetime(p.date_et).map(pd.Timestamp.toordinal)
    out = p[["game_id", "athlete_id", "team_id", "minutes", "starter", "tip", "day"]].sort_values(["athlete_id", "tip"])
    out.to_parquet(path, index=False)
    return out


def frame(h=1):
    return R.frame_at(h)


# ------------------------------------------------------------------ Kalman role state
def kalman_states(log, q, r, kappa, clip, mu0=14.0, P0=120.0):
    """Per-player local-level Kalman filter on minutes in games played (observation noise r, level drift q per
    appearance plus kappa*q per 7 days of absence, robust innovation clipping at clip*sqrt(S)).
    Returns a frame of post-update (athlete_id, tip, day, m, P, n)."""
    pl = log[log.minutes > 0]
    out = []
    for aid, d in pl.groupby("athlete_id", sort=False):
        y = d.minutes.to_numpy(float)
        day = d.day.to_numpy(float)
        m, P = np.empty(len(y)), np.empty(len(y))
        mm, PP, last = mu0, P0, day[0]
        for i in range(len(y)):
            PP = PP + q + kappa * q * max(day[i] - last - 2, 0) / 7.0
            S = PP + r
            e = y[i] - mm
            lim = clip * np.sqrt(S)
            e = max(-lim, min(lim, e))
            K = PP / S
            mm += K * e
            PP = (1 - K) * PP
            m[i], P[i], last = mm, PP, day[i]
        out.append(pd.DataFrame({"athlete_id": aid, "tip": d.tip.to_numpy(), "day": day, "kf_m": m, "kf_P": P}))
    return pd.concat(out, ignore_index=True)


def attach_kalman(f, ks, q, kappa):
    """State as of each row: last post-update state strictly before tip, uncertainty inflated by absence gap."""
    f = f.sort_values("tip")
    ks = ks.sort_values("tip")
    m = pd.merge_asof(f[["tip", "athlete_id"]].assign(_i=f.index), ks, on="tip", by="athlete_id",
                      allow_exact_matches=False).set_index("_i").reindex(f.index)
    return m


def attach_kalman(f, ks, q, kappa):  # noqa: F811  (final version)
    """kf_m, kf_P as of each row (last post-update state strictly before tip); P inflated by the absence gap.
    Rows without history get the prior (mu0=14, P0=120)."""
    f = f.sort_values("tip")
    ksort = ks.sort_values("tip")
    m = pd.merge_asof(f[["tip", "athlete_id"]], ksort, on="tip", by="athlete_id", allow_exact_matches=False)
    m.index = f.index
    day_now = pd.to_datetime(f.tip, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).map(
        pd.Timestamp.toordinal).to_numpy(float)
    gap = np.where(m.day.notna(), np.maximum(day_now - m.day.to_numpy(float) - 2, 0), 0.0)
    out = pd.DataFrame({"kf_m": m.kf_m.fillna(14.0), "kf_P": m.kf_P.fillna(120.0) + q + kappa * q * gap / 7.0})
    return out.reindex(f.index.sort_values())


def workload(f, log):
    """Player workload before each row: minutes in last 3 / 7 days, games in last 7 days, days since last game
    (calendar), on back-to-back (played yesterday)."""
    pl = log[log.minutes > 0].sort_values(["athlete_id", "tip"])
    day_now = pd.to_datetime(f.tip, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).map(
        pd.Timestamp.toordinal).to_numpy(float)
    res = np.zeros((len(f), 5))
    pos = {a: np.array(ix) for a, ix in f.groupby("athlete_id").indices.items()}
    for aid, d in pl.groupby("athlete_id", sort=False):
        ix = pos.get(aid)
        if ix is None:
            continue
        dd = d.day.to_numpy(float)
        cum = np.concatenate([[0], np.cumsum(d.minutes.to_numpy(float))])
        t = day_now[ix]
        hi = np.searchsorted(dd, t, "left")
        l3, l7 = np.searchsorted(dd, t - 3, "left"), np.searchsorted(dd, t - 7, "left")
        res[ix, 0] = cum[hi] - cum[l3]
        res[ix, 1] = cum[hi] - cum[l7]
        res[ix, 2] = hi - l7
        last = np.where(hi > 0, dd[np.maximum(hi - 1, 0)], np.nan)
        res[ix, 3] = np.where(hi > 0, t - last, 30)
        res[ix, 4] = (res[ix, 3] == 1)
    return pd.DataFrame(res, columns=["w3", "w7", "g7", "dsince", "b2b"], index=f.index)
