"""Hierarchical (empirical-Bayes) PA outcome rates and the feature function used by every PA-level model.

Pooling levels: fixed prior -> trailing 365-day league rate -> league by handedness matchup -> player overall ->
player split against the other hand. Shrinkage strengths and half-lives are tuned on validation, per outcome.
Fix relative to Phase I pa.league(): there is no back-fill. A window with little or no earlier data shrinks to a
fixed constant, so no rate depends on any later day.
"""
import numpy as np
import pandas as pd

from labs.baseball.phase2 import data as D

C = D.C
# fixed, data-independent starting point (roughly pre-2015 MLB): out, K, BB, 1B, 2B, 3B, HR
CONST = np.array([0.491, 0.200, 0.080, 0.155, 0.045, 0.005, 0.024])
CONST_N = 3000.0
HALVES = (180, 365, 730, 1500)
N0 = (15, 30, 60, 120, 250, 500, 1000, 2000, 4000)
N1 = (1, 3, 10)
SC_PRIOR = {"whiff": (0.23, 200), "chase": (0.29, 200), "ev": (88.0, 50), "hard": (0.36, 80), "barrel": (0.07, 100),
            "sweet": (0.33, 100), "xba": (0.32, 120), "xwoba": (0.36, 120), "velo": (92.5, 50)}
SC_NUM = {"whiff": ("whiffs", "swings"), "chase": ("chase", "ooz"), "ev": ("ev", "bip"), "hard": ("hard", "bip"),
          "barrel": ("barrel", "bip"), "sweet": ("sweet", "bip"), "xba": ("xba", "bip"), "xwoba": ("xwoba", "bip"),
          "velo": ("velo", "fb")}


def lo(p):
    p = np.clip(p, 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def inv(z):
    return 1 / (1 + np.exp(-z))


class Rates:
    def __init__(self, pa, sc):
        self.pa = pa
        one = np.zeros((len(pa), C + 1))
        one[np.arange(len(pa)), pa.cls.to_numpy()] = 1
        one[:, C] = 1  # last column = PA count
        self.one = one
        # pitcher events also feed a team-bullpen pseudo-pitcher from relief appearances
        rel = (pa.is_sp == 0).to_numpy()
        self.p_key = np.concatenate([pa.pitcher.to_numpy(object), "bp:" + pa.pitteam[rel].to_numpy(object)])
        self.p_day = np.concatenate([pa.day.to_numpy(), pa.day.to_numpy()[rel]])
        self.p_one = np.concatenate([one, one[rel]])
        self.p_side = np.concatenate([pa.bathand.to_numpy(object), pa.bathand.to_numpy(object)[rel]])
        self.b_key, self.b_day = pa.batter.to_numpy(object), pa.day.to_numpy()
        self.b_side = pa.pithand.to_numpy(object)
        self._league()
        self._park()
        self._statcast(sc)
        self.params = None

    # ---------------- league and park
    def _league(self):
        pa, maxd = self.pa, int(self.pa.day.max()) + 400

        def trailing(mask):
            t = np.zeros((maxd, C + 1))
            np.add.at(t, pa.day.to_numpy()[mask], self.one[mask])
            cs = np.vstack([np.zeros(C + 1), np.cumsum(t, 0)])
            d = np.arange(maxd)
            return cs[d] - cs[np.maximum(d - 365, 0)]  # days d-365 .. d-1

        def rate(w, prior, n):
            return (w[:, :C] + n * prior) / (w[:, C:] + n)

        pb = pa.pit_bat.to_numpy() == 1
        self.lg = {0: rate(trailing(~pb), CONST, CONST_N), 1: rate(trailing(pb), CONST, CONST_N)}
        self.lg_combo = {}
        for bh in "RL":
            for ph in "RL":
                m = ((pa.bathand == bh) & (pa.pithand == ph)).to_numpy() & ~pb
                self.lg_combo[bh + ph] = rate(trailing(m), self.lg[0], CONST_N)

    def _park(self):
        pa = self.pa[self.pa.pit_bat == 0]
        key = [pa.site, pa.bathand, pa.season]
        one = pd.DataFrame(self.one[self.pa.pit_bat.to_numpy() == 0], index=pa.index)
        site = one.groupby(key).sum()
        season = one.groupby([pa.bathand, pa.season]).sum()
        self.park = {}
        for s, h in {(a, b) for a, b, _ in site.index}:
            for y in range(2015, 2029):
                num, exp, n = np.zeros(C), np.zeros(C), 0.0
                for prev in (y - 1, y - 2, y - 3):
                    if (s, h, prev) in site.index:
                        r = site.loc[(s, h, prev)].to_numpy()
                        l = season.loc[(h, prev)].to_numpy()
                        num += r[:C]; n += r[C]; exp += r[C] * l[:C] / l[C]
                if n:
                    k = 3000 * exp / n
                    self.park[(s, h, y)] = np.log((num + k) / (exp + k))

    def park_adj(self, q):
        keys = list(zip(q.site, q.bathand, q.season))
        zero = np.zeros(C)
        uniq = {k: self.park.get(k, zero) for k in set(keys)}
        return np.array([uniq[k] for k in keys])

    # ---------------- statcast quality
    def _statcast(self, sc):
        pa = self.pa
        self.sc = {}
        for role in ("batter", "pitcher"):
            s = sc[sc.role == role]
            key, day, V = s.id.to_numpy(object), s.day.to_numpy(), s[D.SC_STATS].to_numpy()
            if role == "pitcher":
                rel = pa[pa.is_sp == 0][["pitcher", "day", "pitteam"]].drop_duplicates(["pitcher", "day"])
                m = s.merge(rel, left_on=["id", "day"], right_on=["pitcher", "day"])
                key = np.concatenate([key, "bp:" + m.pitteam.to_numpy(object)])
                day = np.concatenate([day, m.day.to_numpy()])
                V = np.concatenate([V, m[D.SC_STATS].to_numpy()])
            self.sc[role] = (key, day, V)

    def statcast(self, role, keys, days):
        key, day, V = self.sc[role]
        a = D.asof(key, day, V, keys, days, 365.0)
        col = {n: i for i, n in enumerate(D.SC_STATS)}
        out = {}
        for name, (num, den) in SC_NUM.items():
            if role == "batter" and name == "velo":
                continue
            prior, n = SC_PRIOR[name]
            out[name] = (a[:, col[num]] + n * prior) / (a[:, col[den]] + n)
        return pd.DataFrame(out)

    # ---------------- player rates
    def base_rates(self, q):
        """League overall and handedness-matchup rates for query rows."""
        day, pb = q.day.to_numpy(), q.pit_bat.to_numpy()
        L = np.where(pb[:, None] == 1, self.lg[1][day], self.lg[0][day])
        Lc = L.copy()
        combo = (q.bathand.astype(str) + q.pithand.astype(str)).to_numpy()
        for k, table in self.lg_combo.items():
            m = (combo == k) & (pb == 0)
            Lc[m] = table[day[m]]
        return L, Lc

    def counts(self, side, q, half):
        key, day, one, hand = ((self.b_key, self.b_day, self.one, self.b_side) if side == "bat"
                               else (self.p_key, self.p_day, self.p_one, self.p_side))
        qkey = q.batter.to_numpy(object) if side == "bat" else q.pitcher.to_numpy(object)
        qhand = (q.pithand if side == "bat" else q.bathand).to_numpy(object)
        overall = D.asof(key, day, one, qkey, q.day.to_numpy(), half)
        split = D.asof(key + "|" + hand, day, one, qkey + "|" + qhand, q.day.to_numpy(), half)
        return overall, split

    @staticmethod
    def shrink(overall, split, L, Lc, c, n0, n1):
        o = (overall[:, c] + n0 * L[:, c]) / (overall[:, C] + n0)
        prior = inv(lo(o) + lo(Lc[:, c]) - lo(L[:, c]))
        s = (split[:, c] + n0 * n1 * prior) / (split[:, C] + n0 * n1)
        return o, s

    def tune(self, q, y, halves=HALVES, n0s=N0, n1s=N1):
        """Pick (half-life, n0, n1) per side and outcome by binary log loss of the split rate on validation rows."""
        L, Lc = self.base_rates(q)
        best = {}
        for side in ("bat", "pit"):
            for half in halves:
                o, s = self.counts(side, q, half)
                for c in range(C):
                    yc = y == c
                    for n0 in n0s:
                        for n1 in n1s:
                            p = np.clip(self.shrink(o, s, L, Lc, c, n0, n1)[1], 1e-5, 1 - 1e-5)
                            ll = -np.mean(np.where(yc, np.log(p), np.log1p(-p)))
                            if (side, c) not in best or ll < best[(side, c)][0]:
                                best[(side, c)] = (ll, half, n0, n1)
                print("tuned", side, half, flush=True)
        self.params = {k: v[1:] for k, v in best.items()}
        return self.params

    def rates(self, q):
        """Tuned shrunk rates: dict of (n x C) arrays bat_o, bat_s, pit_o, pit_s, plus L, Lc."""
        L, Lc = self.base_rates(q)
        out = {"L": L, "Lc": Lc}
        for side in ("bat", "pit"):
            o_all, s_all = np.zeros((len(q), C)), np.zeros((len(q), C))
            for half in sorted({self.params[(side, c)][0] for c in range(C)}):
                o, s = self.counts(side, q, half)
                if half == 365 or "n_" + side not in out:
                    out["n_" + side] = o[:, C]
                for c in range(C):
                    h, n0, n1 = self.params[(side, c)]
                    if h == half:
                        o_all[:, c], s_all[:, c] = self.shrink(o, s, L, Lc, c, n0, n1)
            out[side + "_o"], out[side + "_s"] = o_all, s_all
        return out

    def log5(self, r, park, park_weight, use_split=True):
        b, p, L = (r["bat_s"], r["pit_s"], r["Lc"]) if use_split else (r["bat_o"], r["pit_o"], r["L"])
        z = inv(lo(b) + lo(p) - lo(L)) * np.exp(park_weight * park)
        return z / z.sum(1, keepdims=True)

    def features(self, q, park_weight):
        """Returns (feature matrix float32, log5 probabilities, rate dict)."""
        r = self.rates(q)
        park = self.park_adj(q)
        base = self.log5(r, park, park_weight)
        cols = [np.log(np.clip(base[:, 1:], 1e-6, 1)) - np.log(np.clip(base[:, :1], 1e-6, 1))]
        for k in ("bat_o", "bat_s", "pit_o", "pit_s"):
            cols.append(lo(r[k][:, 1:]))
        cols.append(lo(r["Lc"][:, 1:]))
        cols.append(park[:, 1:])
        ctx = np.column_stack([q.bathand == q.pithand, q.bathand == "L", q.pithand == "L", q.tto, q.is_sp, q.home,
                               q.pit_bat, np.log1p(r["n_bat"]), np.log1p(r["n_pit"])]).astype(float)
        cols.append(ctx)
        bs = self.statcast("batter", q.batter.to_numpy(object), q.day.to_numpy())
        ps = self.statcast("pitcher", q.pitcher.to_numpy(object), q.day.to_numpy())
        cols.append(bs.to_numpy())
        cols.append(ps.to_numpy())
        X = np.column_stack(cols).astype("float32")
        return X, base, r


N_CTX = 9
N_SC = 8 + 9
N_STATCAST = N_SC  # statcast columns are the last N_SC columns of the feature matrix
