"""Match loading and the single chronological pass that produces pre-match state.

Leakage rules:
 * player A is the alphabetically smaller normalised name, so y = 1{A won} carries no outcome information;
 * tourney_date is the tournament START: matches are ordered by (date, round) and every feature is read
   BEFORE the state is updated with that match;
 * no statistic of the match being predicted (including its duration) enters a feature;
 * rest is measured between tournament start dates, within-event load only from earlier rounds.
"""
import math
import re
import unicodedata
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from apex import RAW

YEARS = range(2000, 2027)
ROUND_ORDER = {"RR": 0, "R128": 1, "R64": 2, "R32": 3, "R16": 4, "QF": 5, "SF": 6, "BR": 7, "3rd/4th": 7, "F": 8}
SURFACES = ("Hard", "Clay", "Grass", "Carpet")
SPLIT_YEARS = {"warm": range(2000, 2005), "train": range(2005, 2021), "val": range(2021, 2024),
               "test": range(2024, 2027)}


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    return " ".join(re.sub(r"[^a-z ]", " ", s).split())


def parse_score(score: str, best_of: int):
    """-> (games_total, sets_played, completed, standard_format, games_first, games_second)."""
    s = str(score)
    incomplete = bool(re.search(r"RET|W/O|DEF|WALK|ABD|UNP|ABN|UNK|Played", s, re.I))
    games_w = games_l = sets_w = sets_l = 0
    standard = True
    for tok in s.split():
        m = re.match(r"^(\[?)(\d+)-(\d+)\]?(\(\d+\))?$", tok)
        if not m:
            continue
        a, b = int(m.group(2)), int(m.group(3))
        if m.group(1):  # match tiebreak in place of a deciding set
            standard = False
            games_w += a > b
            games_l += b > a
        else:
            games_w += a
            games_l += b
            if max(a, b) < 6:
                standard = False
        sets_w += a > b
        sets_l += b > a
    completed = not incomplete and sets_w == best_of // 2 + 1 and sets_l < sets_w
    return games_w + games_l, sets_w + sets_l, completed, standard, games_w, games_l


def load(tour: str) -> pd.DataFrame:
    frames = [pd.read_csv(RAW / "tennis" / "tmlweb" / f"{tour}_{y}.csv", low_memory=False) for y in YEARS]
    d = pd.concat(frames, ignore_index=True)
    d = d[d["winner_name"].notna() & d["loser_name"].notna() & d["score"].notna()]
    d = d[~d["score"].astype(str).str.contains(r"W/O|Walk", case=False, regex=True)]
    d["w"] = d["winner_name"].map(norm)
    d["l"] = d["loser_name"].map(norm)
    d["date"] = pd.to_datetime(d["tourney_date"].astype(int).astype(str), format="%Y%m%d")
    d["rorder"] = d["round"].map(ROUND_ORDER).fillna(0).astype(int)
    d["surface"] = d["surface"].where(d["surface"].isin(SURFACES), "Hard")
    d["best_of"] = np.where(d["best_of"] == 5, 5, 3)
    d = d.drop_duplicates(["tourney_id", "date", "round", "w", "l", "score"])
    d = d.sort_values(["date", "rorder", "tourney_id", "match_num"], kind="stable").reset_index(drop=True)
    d["season"] = (d["date"] + pd.Timedelta(days=7)).dt.year  # late-December events open the next season
    return d


def split_of(season: int) -> str:
    return next(k for k, v in SPLIT_YEARS.items() if season in v)


class Elo:
    def __init__(self, k0: float):
        self.k0 = k0
        self.r = defaultdict(lambda: 1500.0)
        self.n = defaultdict(int)

    def diff(self, a, b):
        return self.r.get(a, 1500.0) - self.r.get(b, 1500.0)

    def update(self, w, l):
        e = 1 / (1 + 10 ** (-self.diff(w, l) / 400))
        kw = self.k0 / (self.n[w] + 5) ** 0.4
        kl = self.k0 / (self.n[l] + 5) ** 0.4
        self.r[w] += kw * (1 - e)
        self.r[l] -= kl * (1 - e)
        self.n[w] += 1
        self.n[l] += 1


class ServeReturn:
    """Opponent-adjusted serve / return deviations (in point-win probability) with shrinkage.

    Each player carries an overall deviation and a surface-specific residual. An observation of `n` serve
    points moves the estimate by n / (decayed_points + n + prior) times its surprise, i.e. a precision
    weighted update toward 0 (the tour mean) with exponential forgetting.
    """

    def __init__(self, prior: float, half_life: float, surface_prior: float):
        self.prior, self.hl, self.sprior = prior, half_life, surface_prior
        self.state = {}  # key -> [deviation, decayed points, last date ordinal]
        self.mu = {}

    def _get(self, key, day):
        s = self.state.get(key)
        if s is None:
            return 0.0, 0.0
        return s[0], s[1] * 0.5 ** ((day - s[2]) / self.hl)

    def tour_mean(self, surface):
        return self.mu.get(surface, 0.63 if self.mu == {} else float(np.mean(list(self.mu.values()))))

    def deviations(self, p, surface, day):
        """(serve, return) overall and surface-adjusted."""
        s, r = self._get(("s", p), day)[0], self._get(("r", p), day)[0]
        ss, rs = self._get(("s", p, surface), day)[0], self._get(("r", p, surface), day)[0]
        return s, r, s + ss, r + rs

    def predict(self, a, b, surface, day):
        """(P(A wins serve point), P(B wins serve point), same without surface terms)."""
        mu = self.tour_mean(surface)
        a_ = self.deviations(a, surface, day)
        b_ = self.deviations(b, surface, day)
        return mu + a_[2] - b_[3], mu + b_[2] - a_[3], mu + a_[0] - b_[1], mu + b_[0] - a_[1]

    def update(self, server, returner, surface, day, won, n):
        mu = self.tour_mean(surface)
        obs = won / n
        sd = self.deviations(server, surface, day)
        rd = self.deviations(returner, surface, day)
        err = obs - (mu + sd[2] - rd[3])
        for key, sign, prior in ((("s", server), 1, self.prior), (("r", returner), -1, self.prior),
                                 (("s", server, surface), 1, self.sprior),
                                 (("r", returner, surface), -1, self.sprior)):
            dev, pts = self._get(key, day)
            self.state[key] = [dev + sign * err * n / (pts + n + prior), pts + n, day]
        self.mu[surface] = mu + 0.003 * (obs - mu)


def rows_in_order(d: pd.DataFrame):
    cols = ["tourney_id", "match_num", "date", "surface", "best_of", "round", "score", "w", "l",
            "winner_name", "loser_name", "winner_rank", "loser_rank", "winner_rank_points",
            "loser_rank_points", "winner_age", "loser_age", "w_svpt", "w_1stWon", "w_2ndWon", "l_svpt",
            "l_1stWon", "l_2ndWon", "season", "tourney_level"]
    return d[cols].itertuples(index=False)


def serve_obs(m):
    """[(server, returner, points_won, points)] for the two servers, empty if statistics are missing/bad."""
    out = []
    for srv, ret, n, a, b in ((m.w, m.l, m.w_svpt, m.w_1stWon, m.w_2ndWon),
                              (m.l, m.w, m.l_svpt, m.l_1stWon, m.l_2ndWon)):
        if n == n and a == a and b == b and n >= 10 and 0 <= a + b <= n:
            out.append((srv, ret, a + b, n))
    return out


def tune_elo(d: pd.DataFrame):
    """Val-only (2021-2023) choice of K for overall and surface Elo and of the blend weight."""
    season = d["season"].to_numpy()
    res = {}
    for k0 in (100, 150, 200, 250, 350):
        o, s = Elo(k0), {x: Elo(k0) for x in SURFACES}
        diffs = np.empty((len(d), 2))
        a_won = np.empty(len(d))
        for i, m in enumerate(rows_in_order(d)):
            a, b = sorted((m.w, m.l))
            diffs[i] = o.diff(a, b), s[m.surface].diff(a, b)
            a_won[i] = a == m.w
            o.update(m.w, m.l)
            s[m.surface].update(m.w, m.l)
        res[k0] = (diffs, a_won)
    val = (season >= 2021) & (season <= 2023)

    def ll(diff, y):
        p = 1 / (1 + 10 ** (-diff / 400))
        return float(-np.mean(np.log(np.where(y == 1, p, 1 - p))))

    y = res[100][1][val]
    k_o = min(res, key=lambda k: ll(res[k][0][val, 0], y))
    k_s = min(res, key=lambda k: ll(res[k][0][val, 1], y))
    ws = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0)
    w = min(ws, key=lambda w: ll((1 - w) * res[k_o][0][val, 0] + w * res[k_s][0][val, 1], y))
    return {"k_overall": k_o, "k_surface": k_s, "w_surface": w}


def tune_serve(d: pd.DataFrame):
    """Val-only choice of shrinkage priors and half-life by binomial log loss of serve points."""
    best = None
    for prior in (200, 400, 800, 1600):
        for hl in (180, 365, 730):
            for sprior in (1500, 5000, 15000):
                sr = ServeReturn(prior, hl, sprior)
                loss = pts = 0.0
                for m in rows_in_order(d):
                    if m.season > 2023:
                        break
                    day = m.date.toordinal()
                    obs = serve_obs(m)
                    if m.season >= 2021:
                        for srv, ret, won, n in obs:
                            p = min(max(sr.predict(srv, ret, m.surface, day)[0], 0.3), 0.9)
                            loss -= won * math.log(p) + (n - won) * math.log(1 - p)
                            pts += n
                    for srv, ret, won, n in obs:
                        sr.update(srv, ret, m.surface, day, won, n)
                if best is None or loss / pts < best[0]:
                    best = (loss / pts, {"prior": prior, "half_life": hl, "surface_prior": sprior})
    return best[1]


FEATURE_GROUPS = {
    "rank": ["rank", "points"],
    "surface": ["surf_elo", "sr_surface"],
    "serve_return": ["sr"],
    "form": ["form"],
    "fatigue": ["games_8d", "games_event"],
    "rest": ["rest", "layoff"],
    "age": ["age", "age_curve"],
    "h2h": ["h2h"],
}
FEATURES = ["elo", "elo_bo5"] + [f for g in FEATURE_GROUPS.values() for f in g]


def build(d: pd.DataFrame, elo_p: dict, sr_p: dict):
    """One chronological pass. Returns (table of pre-match features, final state dict)."""
    o = Elo(elo_p["k_overall"])
    s = {x: Elo(elo_p["k_surface"]) for x in SURFACES}
    sr = ServeReturn(sr_p["prior"], sr_p["half_life"], sr_p["surface_prior"])
    form = defaultdict(lambda: deque(maxlen=10))
    hist = defaultdict(lambda: deque(maxlen=20))  # (date ordinal, tourney_id, games)
    h2h = defaultdict(int)  # (winner, loser) -> wins
    meta_last = {}
    w_s = elo_p["w_surface"]
    out, seen = [], defaultdict(int)
    for m in rows_in_order(d):
        a, b = sorted((m.w, m.l))
        if a == b:
            continue
        a_won = a == m.w
        day = m.date.toordinal()
        tid = m.tourney_id
        ra, rb = (m.winner_rank, m.loser_rank) if a_won else (m.loser_rank, m.winner_rank)
        pa_, pb_ = ((m.winner_rank_points, m.loser_rank_points) if a_won
                    else (m.loser_rank_points, m.winner_rank_points))
        aa, ab = (m.winner_age, m.loser_age) if a_won else (m.loser_age, m.winner_age)
        ra, rb = (ra if ra == ra else 1500), (rb if rb == rb else 1500)
        pa_, pb_ = (pa_ if pa_ == pa_ else 0), (pb_ if pb_ == pb_ else 0)
        d_elo = o.diff(a, b)
        d_surf = s[m.surface].diff(a, b)
        spa, spb, spa0, spb0 = (min(max(v, 0.3), 0.9) for v in sr.predict(a, b, m.surface, day))

        def load_feats(p):
            h = hist[p]
            games_8d = sum(g for t, ti, g in h if ti != tid and day - t <= 8)
            games_event = sum(g for t, ti, g in h if ti == tid)
            prev = [t for t, ti, g in h if ti != tid]
            rest = day - prev[-1] if prev else 90
            return games_8d, games_event, max(rest, 0)

        ga8, gae, resta = load_feats(a)
        gb8, gbe, restb = load_feats(b)
        fa = sum(form[a]) / (len(form[a]) + 3)
        fb = sum(form[b]) / (len(form[b]) + 3)
        hw, hl_ = h2h[(a, b)], h2h[(b, a)]
        aa_ok = aa == aa and ab == ab
        games, sets, completed, standard, _, _ = parse_score(m.score, m.best_of)
        key = f"{tid}-{m.match_num}-{a}-{b}".replace(" ", "_")
        seen[key] += 1
        if seen[key] > 1:
            key += f"-{seen[key]}"
        out.append({
            "event_id": key, "event_time": m.date, "season": m.season, "surface": m.surface,
            "best_of": m.best_of, "level": str(m.tourney_level), "y": int(a_won),
            "games": games, "sets": sets, "completed": completed, "standard": standard,
            "min_prior": min(o.n.get(a, 0), o.n.get(b, 0)),
            "elo_overall": d_elo, "elo_surface": d_surf, "elo_blend": (1 - w_s) * d_elo + w_s * d_surf,
            "spa": spa, "spb": spb,
            "elo": d_elo * math.log(10) / 400,
            "elo_bo5": d_elo * math.log(10) / 400 * (m.best_of == 5),
            "rank": math.log(rb) - math.log(ra),
            "points": math.log1p(pa_) - math.log1p(pb_),
            "surf_elo": (d_surf - d_elo) * math.log(10) / 400,
            "sr_surface": (spa - spb) - (spa0 - spb0),
            "sr": spa0 - spb0,
            "form": fa - fb,
            "games_8d": (ga8 - gb8) / 30,
            "games_event": (gae - gbe) / 30,
            "rest": math.log1p(resta) - math.log1p(restb),
            "layoff": float(resta > 60) - float(restb > 60),
            "age": (aa - ab) if aa_ok else 0.0,
            "age_curve": ((aa - 26) ** 2 - (ab - 26) ** 2) / 10 if aa_ok else 0.0,
            "h2h": (hw - hl_) / (hw + hl_ + 3),
        })
        # ---- state updates (strictly after the features were read) ----
        e = 1 / (1 + 10 ** (-o.diff(m.w, m.l) / 400))
        form[m.w].append(1 - e)
        form[m.l].append(-(1 - e))
        o.update(m.w, m.l)
        s[m.surface].update(m.w, m.l)
        h2h[(m.w, m.l)] += 1
        for p in (m.w, m.l):
            hist[p].append((day, tid, games))
        for srv, ret, won, n in serve_obs(m):
            sr.update(srv, ret, m.surface, day, won, n)
        for p, name, rank in ((m.w, m.winner_name, m.winner_rank), (m.l, m.loser_name, m.loser_rank)):
            meta_last[p] = {"name": name, "rank": rank, "date": m.date, "day": day}
    return pd.DataFrame(out), {"elo": o, "surface": s, "sr": sr, "players": meta_last}
