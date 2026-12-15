"""Bayesian dynamic state-space ratings for NFL team scoring (Kalman filter, Gaussian linear).

Latent states (points scale, relative to league average):
  o_T  offence of team T excluding its quarterback        d_T  defence of team T (positive = good)
  q_Q  quarterback Q (points per game above an average starter, enters his team's offence)
  mu   league average points per team,  hfa  home-field advantage in points.
Observation for game (home h, away a):
  margin = hfa*home + (o_h + d_h + q_h) - (o_a + d_a + q_a) + e_m,        e_m ~ N(0, s_m^2)
  total  = 2*mu + (o_h - d_h + q_h) + (o_a - d_a + q_a) + e_t,             e_t ~ N(0, s_t^2)
  (optional) offensive EPA sum of team i vs j:  x_i = kappa*(o_i - d_j + q_i) + e_x, e_x ~ N(0, s_x^2)
Dynamics: weekly random walk (sd sw_t for team states, sw_q for QBs, per week elapsed); at each season boundary
  x <- rho*x and add variance ss^2 (offseason regression);  new QB prior: N(a0 + a1*draft_feature, tq0^2); new team N(0,t0^2).
Estimation: type-II maximum likelihood = prequential Gaussian predictive likelihood of (margin,total) (Kalman
innovations), L-BFGS-B on log/logit parameters.  Cost: ~250 active states, O(n^2) per scalar update, ~2 s per pass.
"""
import json
import math

import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm

from . import data as D

CAP = 420
REPL = ("q", "__repl__")   # virtual replacement-level QB (prior mean a0, never updated)
NAMES = ["sw_t", "sw_q", "rho_t", "rho_q", "ss_t", "ss_q", "t0", "tq0", "a0", "a1", "s_m", "s_t", "s_mu", "s_hfa",
         "kappa", "s_x"]
DEFAULT = dict(sw_t=0.6, sw_q=0.5, rho_t=0.7, rho_q=0.9, ss_t=2.0, ss_q=1.0, t0=3.0, tq0=2.5, a0=-1.0, a1=2.0,
               s_m=13.0, s_t=13.0, s_mu=0.4, s_hfa=0.15, kappa=1.0, s_x=8.0)
LOGS = {"sw_t", "sw_q", "ss_t", "ss_q", "t0", "tq0", "s_m", "s_t", "s_mu", "s_hfa", "kappa", "s_x"}
LOGIT = {"rho_t", "rho_q"}
# extra split parameters (variant "split": separate offence / defence dynamics)
SPLIT_EXTRA = dict(sw_d=0.6, rho_d=0.7, ss_d=2.0)


def to_vec(p, names):
    return np.array([math.log(p[n]) if n in LOGS or n in ("sw_d", "ss_d") else float(logit(p[n])) if n in LOGIT or n == "rho_d" else p[n]
                     for n in names])


def from_vec(v, names, base):
    p = dict(base)
    for n, x in zip(names, v):
        p[n] = math.exp(x) if n in LOGS or n in ("sw_d", "ss_d") else float(expit(x)) if n in LOGIT or n == "rho_d" else float(x)
    return p


def pick_feature(pick):
    return 0.0 if not (pick == pick) else 1.0 - math.log(max(pick, 1.0)) / math.log(260.0)


class Filter:
    def __init__(self, p, picks, split=False):
        self.p, self.picks, self.split = p, picks, split
        self.m = np.zeros(CAP)
        self.P = np.zeros((CAP, CAP))
        self.slot, self.kind, self.free, self.n = {}, {}, [], 0
        self.last_week, self.last_start, self.archive = {}, {}, {}
        self.season = None
        self.mu, self.hfa = self.alloc(("mu",), 22.0, 4.0), self.alloc(("hfa",), 2.0, 1.5 ** 2)

    # ---- state bookkeeping
    def alloc(self, key, mean, var):
        if key in self.slot:
            return self.slot[key]
        s = self.free.pop() if self.free else self.n
        if s == self.n:
            self.n += 1
        self.slot[key], self.m[s] = s, mean
        self.P[s, :] = 0.0
        self.P[:, s] = 0.0
        self.P[s, s] = var
        return s

    def qb_prior(self, q):
        p = self.p
        return p["a0"] + p["a1"] * pick_feature(self.picks.get(q, np.nan)), p["tq0"] ** 2

    def ensure(self, key, season=None):
        if key in self.slot:
            return self.slot[key]
        if key == REPL:
            s = self.alloc(key, self.p["a0"], self.p["tq0"] ** 2)
        elif key[0] == "q":
            if key in self.archive:
                mean, var = self.archive.pop(key)
                var += 0.5 * self.p["tq0"] ** 2
            else:
                mean, var = self.qb_prior(key[1])
            s = self.alloc(key, mean, var)
        else:
            s = self.alloc(key, 0.0, self.p["t0"] ** 2)
        self.last_week[key] = 1
        return s

    def new_season(self, season):
        p, n = self.p, self.n
        rho = np.ones(n)
        add = np.zeros(n)
        for key, s in self.slot.items():
            if key[0] in ("o", "d"):
                r = p["rho_d"] if (key[0] == "d" and self.split) else p["rho_t"]
                a = p["ss_d"] if (key[0] == "d" and self.split) else p["ss_t"]
                rho[s], add[s] = r, a * a
            elif key == REPL:
                pass
            elif key[0] == "q":
                rho[s], add[s] = p["rho_q"], p["ss_q"] ** 2
            elif key == ("mu",):
                add[s] = p["s_mu"] ** 2
            elif key == ("hfa",):
                add[s] = p["s_hfa"] ** 2
        self.m[:n] *= rho
        self.P[:n, :n] *= np.outer(rho, rho)
        self.P[np.arange(n), np.arange(n)] += add
        for key in list(self.slot):
            self.last_week[key] = 1
            if key == REPL:
                continue
            if key[0] == "q" and season - self.last_start.get(key, season) > 3:   # idle QB leaves the active state
                s = self.slot.pop(key)
                self.archive[key] = (self.m[s], self.P[s, s])
                self.P[s, :] = 0.0
                self.P[:, s] = 0.0
                self.m[s] = 0.0
                self.free.append(s)
        self.season = season

    def touch(self, key, week):
        s = self.ensure(key)
        w = max(0, week - self.last_week.get(key, week))
        if key == REPL:
            return s
        if w:
            p = self.p
            sd = p["sw_q"] if key[0] == "q" else (p["sw_d"] if (key[0] == "d" and self.split) else p["sw_t"])
            self.P[s, s] += sd * sd * w
            self.last_week[key] = week
        return s

    # ---- prediction and update
    def design(self, h, a, hq, aq, neutral, kind):
        """sparse H row for margin / total / epa-home / epa-away: (indices, coefficients, constant)."""
        S = self.slot
        if kind == "m":
            idx = [S[("o", h)], S[("d", h)], S[("o", a)], S[("d", a)]]
            co = [1.0, 1.0, -1.0, -1.0]
            if hq:
                idx.append(S[hq]); co.append(1.0)
            if aq:
                idx.append(S[aq]); co.append(-1.0)
            if not neutral:
                idx.append(self.hfa); co.append(1.0)
        else:
            idx = [S[("o", h)], S[("d", h)], S[("o", a)], S[("d", a)], self.mu]
            co = [1.0, -1.0, 1.0, -1.0, 2.0]
            if hq:
                idx.append(S[hq]); co.append(1.0)
            if aq:
                idx.append(S[aq]); co.append(1.0)
        return np.array(idx), np.array(co)

    def moments(self, idx, co):
        return float(co @ self.m[idx]), float(co @ self.P[np.ix_(idx, idx)] @ co)

    def update(self, idx, co, y, R, const=0.0, ll=False):
        PH = self.P[: self.n][:, idx] @ co
        mean = float(co @ self.m[idx]) + const
        S = float(co @ PH[idx]) + R
        innov = y - mean
        self.m[: self.n] += PH * (innov / S)
        self.P[: self.n, : self.n] -= np.outer(PH, PH) / S
        return -0.5 * (math.log(2 * math.pi * S) + innov * innov / S)


def run(g, p, picks, epa=None, split=False, cand=None, score_from=2006, score_to=2100, collect=True, use_qb=True):
    """Run filter over all games (chronological).  epa: dict (game_id, team)->epa_sum minus centre (or None).
    cand: optional callable(i, row) -> (home_list, away_list) of [(qb_id, weight)] for the *prediction*; default is the
    listed starter (oracle).  Returns per-game dict of prediction arrays and the points log-likelihood on the score window."""
    F = Filter(p, picks, split)
    if not use_qb:
        g = g.assign(home_qb_id=np.nan, away_qb_id=np.nan)
        cand = None
    n = len(g)
    out = {k: np.full(n, np.nan) for k in ("mm", "vm", "mt", "vt", "cm")}
    comps = [None] * n
    LL, season = 0.0, None
    cols = g[["season", "week", "home_team", "away_team", "neutral", "home_qb_id", "away_qb_id", "home_score",
              "away_score", "played", "game_id"]].itertuples(index=False)
    for i, x in enumerate(cols):
        if x.season != season:
            if season is not None:
                F.new_season(x.season)
            else:
                F.season = x.season
            season = x.season
        h, a = x.home_team, x.away_team
        for t in (h, a):
            F.touch(("o", t), x.week); F.touch(("d", t), x.week)
        hl, al = (cand(i, x) if (cand and collect) else ([(x.home_qb_id, 1.0)], [(x.away_qb_id, 1.0)]))
        hl = [(q, w) for q, w in hl]
        for q, _ in hl + al:
            if isinstance(q, str):
                F.touch(("q", q), x.week)
            elif cand and collect:
                F.touch(REPL, x.week)
        cm = []
        for qh, wh in (hl if collect else []):
            for qa, wa in al:
                kh = ("q", qh) if isinstance(qh, str) else (REPL if cand else None)
                ka = ("q", qa) if isinstance(qa, str) else (REPL if cand else None)
                im, cmg = F.design(h, a, kh, ka, x.neutral, "m")
                it, ct = F.design(h, a, kh, ka, x.neutral, "t")
                mm, vm = F.moments(im, cmg)
                mt, vt = F.moments(it, ct)
                cm.append((wh * wa, mm, vm, mt, vt))
        if collect:
            comps[i] = cm
            w = np.array([c[0] for c in cm])
            out["mm"][i] = sum(c[0] * c[1] for c in cm) / w.sum()
            out["mt"][i] = sum(c[0] * c[3] for c in cm) / w.sum()
            out["vm"][i] = cm[0][2]
            out["vt"][i] = cm[0][4]
        if not x.played:
            continue
        hq = ("q", x.home_qb_id) if isinstance(x.home_qb_id, str) else None
        aq = ("q", x.away_qb_id) if isinstance(x.away_qb_id, str) else None
        for q in (hq, aq):
            if q:
                F.touch(q, x.week)
                F.last_start[q] = x.season
        im, cmg = F.design(h, a, hq, aq, x.neutral, "m")
        it, ct = F.design(h, a, hq, aq, x.neutral, "t")
        # NOTE: the state-only (no noise) means are used for prediction; noise is added in scoring.
        l1 = F.update(im, cmg, float(x.home_score - x.away_score), p["s_m"] ** 2)
        l2 = F.update(it, ct, float(x.home_score + x.away_score), p["s_t"] ** 2)
        if score_from <= x.season <= score_to:
            LL += l1 + l2
        if epa is not None:
            for (tm, op, q) in ((h, a, hq), (a, h, aq)):
                e = epa.get((x.game_id, tm))
                if e is None:
                    continue
                idx = [F.slot[("o", tm)], F.slot[("d", op)]] + ([F.slot[q]] if q else [])
                co = np.array([p["kappa"], -p["kappa"]] + ([p["kappa"]] if q else []))
                F.update(np.array(idx), co, e, p["s_x"] ** 2)
    out["comps"] = comps
    out["ll"] = LL
    out["filter"] = F
    return out


def epa_dict(centre=None):
    t = D.team_game_pbp()
    c = t.epa_sum.mean() if centre is None else centre
    return {(r.game_id, r.posteam): r.epa_sum - c for r in t.itertuples()}, c
