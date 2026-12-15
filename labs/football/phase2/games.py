"""NFL-E10 (tuned QB-aware Elo) and NFL-E11 (roster-aware features over it).

uv run python -m labs.football.phase2.games tune   -> validation only
uv run python -m labs.football.phase2.games        -> tune, then test and save
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from apex import SEED, experiment, metrics as M
from labs.football.games import devig
from labs.football.phase2 import common as C

warnings.filterwarnings("ignore", category=FutureWarning)
HERE = Path(__file__).resolve().parent
RUN = "uv run python -m labs.football.phase2.games"

# ------------------------------------------------------------------ QB-aware Elo
GRID = {"k": [10, 14, 18, 22, 26, 32, 40], "hfa": [0, 8, 15, 25, 35, 45, 55, 65], "carry": [0.4, 0.5, 0.6, 0.67, 0.75, 0.85],
        "c": [0, 200, 350, 500, 650, 800, 1000], "clev": [0, 50, 100, 200, 300, 400, 550], "beta": [0.0, 0.02, 0.05, 0.1, 0.2, 0.35],
        "qb_hl": [12, 20, 32, 48, 80], "qb_k": [100, 175, 250, 400, 600], "qb_prior": [-0.15, -0.1, -0.05, 0.0],
        "draft": [0.0, 0.02, 0.04, 0.07], "rest": [0, 1.5, 3, 5, 8], "hfa_lr": [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0],
        "playoff": [0.85, 1.0, 1.1, 1.2, 1.3], "mov": [True]}
START = {"k": 20, "hfa": 35, "carry": 0.67, "c": 500, "clev": 0, "beta": 0.2, "qb_hl": 32, "qb_k": 250,
         "qb_prior": -0.05, "draft": 0.02, "rest": 1.5, "hfa_lr": 0.25, "playoff": 1.1, "mov": True}


class Elo:
    def __init__(self, g, qb):
        picks = dict(zip(*[C.players_table()[c] for c in ("gsis_id", "draft_pick")]))
        self.rows = list(zip(g.season, g.game_id, g.home_team, g.away_team, g.result, (g.location != "Neutral"),
                             g.home_qb_id, g.away_qb_id, (g.home_rest - g.away_rest).clip(-7, 7),
                             (g.game_type != "REG")))
        self.qb, self.picks = qb, picks

    def run(self, p, state=False):
        r, base, Q, last, season = {}, {}, {}, {}, None
        dec = 0.5 ** (1 / p["qb_hl"])
        hadj = 0.0
        out = np.zeros(len(self.rows))

        def val(q):
            pick = self.picks.get(q, np.nan)
            # draft-position prior for quarterbacks with little history
            prior = p["qb_prior"] + p["draft"] * (1.0 if pick <= 10 else 0.5 if pick <= 64 else -0.5 if pick != pick else 0.0)
            s, n = Q.get(q, (0.0, 0.0))
            return (s + p["qb_k"] * prior) / (n + p["qb_k"])

        for i, (ssn, gid, h, a, res, home, hq, aq, rest, po) in enumerate(self.rows):
            if ssn != season:
                r = {t: 1500 + p["carry"] * (v - 1500) for t, v in r.items()}
                season = ssn
            if not isinstance(hq, str):
                hq = last.get(h)
            if not isinstance(aq, str):
                aq = last.get(a)
            vh, va = val(hq), val(aq)
            bh, ba = base.get(h, vh), base.get(a, va)
            d = (r.get(h, 1500.0) - r.get(a, 1500.0) + (p["hfa"] + hadj if home else 0.0)
                 + p["c"] * ((vh - bh) - (va - ba)) + p["clev"] * (vh - va) + p["rest"] * rest)
            if po:
                d *= p["playoff"]
            out[i] = d
            if res != res:
                continue
            e = 1 / (1 + 10 ** (-d / 400))
            s = 0.5 if res == 0 else float(res > 0)
            wd = d if res > 0 else -d
            mult = np.log(abs(res) + 1) * 2.2 / (max(wd, -400) * 0.001 + 2.2) if res != 0 else 1.0
            delta = p["k"] * mult * (s - e)
            r[h], r[a] = r.get(h, 1500.0) + delta, r.get(a, 1500.0) - delta
            if home:
                hadj += p["hfa_lr"] * (s - e)
            base[h] = bh + p["beta"] * (vh - bh)
            base[a] = ba + p["beta"] * (va - ba)
            last[h], last[a] = hq, aq
            for q, epa, n in self.qb.get(gid, []):
                s0, n0 = Q.get(q, (0.0, 0.0))
                Q[q] = (s0 * dec + epa, n0 * dec + n)
        return (out, r) if state else out


def prob(d):
    return 1 / (1 + 10 ** (-d / 400))


def tune_elo(g, qb):
    """Random search then coordinate descent; objective is validation log loss only."""
    g = g[g.season <= max(C.VAL)].reset_index(drop=True)
    E = Elo(g, qb)
    m = (g.season.isin(C.VAL) & (g.result != 0)).to_numpy()
    y = (g.result.to_numpy(float)[m] > 0).astype(float)
    ll = lambda p: M.log_loss(y, prob(E.run(p))[m])
    rng = np.random.default_rng(SEED)
    best, bp, n = ll(START), dict(START), 1
    for _ in range(250):
        p = {k: v[rng.integers(len(v))] for k, v in GRID.items()}
        v = ll(p)
        n += 1
        if v < best:
            best, bp = v, p
    for _ in range(5):
        changed = False
        for key, vals in GRID.items():
            for x in vals:
                if x == bp[key]:
                    continue
                v = ll({**bp, key: x})
                n += 1
                if v < best - 1e-6:
                    best, bp, changed = v, {**bp, key: x}, True
        if not changed:
            break
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in bp.items()}, best, n


# ------------------------------------------------------------------ roster features
OL = {"T", "G", "C", "OL", "OT", "OG"}


def roster_features(g, snap, inj):
    """Per game, home-minus-away availability and offensive-line features, from earlier games and this week's report."""
    by_game = {k: v for k, v in snap.groupby(["game_id", "team"])}
    status = {(r.game_id, r.gsis_id): r.report_status for r in inj.itertuples() if isinstance(r.report_status, str)}
    onrep = {}
    for r in inj.itertuples():
        if r.report_status in C.STATUS_W:
            onrep.setdefault((r.game_id, r.team), []).append((r.gsis_id, C.STATUS_W[r.report_status]))
    qbs = set(snap.gsis_id[snap.position == "QB"])
    hist, rows = {}, []
    for x in g.itertuples():
        rec = {"game_id": x.game_id}
        for side, tm in (("home", x.home_team), ("away", x.away_team)):
            h = hist.get(tm, [])
            f = {"inj_off": 0.0, "inj_def": 0.0, "inj_ol": 0.0, "ol_cont": 0.0, "ol_ready": 0.0}
            if h:
                recent = h[-4:]
                role_o, role_d, is_ol = {}, {}, set()
                for game in recent:
                    for pid, (op, dp, pos) in game.items():
                        role_o[pid] = role_o.get(pid, 0.0) + op / len(recent)
                        role_d[pid] = role_d.get(pid, 0.0) + dp / len(recent)
                        if pos in OL:
                            is_ol.add(pid)
                for pid, w in onrep.get((x.game_id, tm), []):
                    if pid in qbs:
                        continue
                    f["inj_off"] += w * role_o.get(pid, 0.0)
                    f["inj_def"] += w * role_d.get(pid, 0.0)
                    if pid in is_ol:
                        f["inj_ol"] += w * role_o.get(pid, 0.0)
                top = lambda game: set(sorted((p for p, v in game.items() if v[2] in OL and v[0] > 0),
                                              key=lambda p: (-game[p][0], p))[:5])
                tops = [top(game) for game in h[-4:]]
                if len(tops) > 1:
                    prev = tops[:-1]
                    f["ol_cont"] = sum(sum(p in t for t in prev) / len(prev) for p in tops[-1]) / 5
                prim = sorted(is_ol, key=lambda p: (-role_o[p], p))[:5]
                f["ol_ready"] = sum((h[-1].get(p, (0,))[0] > 0.5) and status.get((x.game_id, p)) not in ("Out", "Doubtful")
                                    for p in prim) / 5
            for k, v in f.items():
                rec[f"{side}_{k}"] = v
            now = by_game.get((x.game_id, tm))
            if now is not None:
                hist.setdefault(tm, []).append({r.gsis_id: (r.offense_pct, r.defense_pct, r.position)
                                                for r in now.itertuples()})
        rows.append(rec)
    t = pd.DataFrame(rows)
    for k in ("inj_off", "inj_def", "inj_ol", "ol_cont", "ol_ready"):
        t[f"d_{k}"] = t[f"home_{k}"] - t[f"away_{k}"]
    return t


SPECS = {"qbelo_recal": [], "roster_inj": ["d_inj_off", "d_inj_def"], "roster_ol": ["d_inj_ol", "d_ol_cont", "d_ol_ready"],
         "roster_both": ["d_inj_off", "d_inj_def", "d_inj_ol", "d_ol_cont", "d_ol_ready"]}


def walk_logit(d, cols, seasons, c):
    out = np.full(len(d), np.nan)
    X = d[["elo_logit", *cols]].to_numpy(float)
    y = (d.result > 0).to_numpy()
    ok = (d.result.notna() & (d.result != 0) & (d.season >= 2013)).to_numpy()
    for s in seasons:
        tr, te = ok & (d.season < s).to_numpy(), (d.season == s).to_numpy()
        out[te] = LogisticRegression(C=c, max_iter=5000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out


def status_of(delta, hi, effect):
    return "Rejected" if delta >= 0 else "Preliminary" if hi < 0 and delta <= effect else "Inconclusive"


def save(eid, title, hyps, df, base, prim, effect, models, weak, nxt, extra_text="", ablations=None):
    t = df[df.split == "test"]
    day = t.event_time.astype(str).str[:10].to_numpy()
    loss = lambda n: M.log_loss_each(t.y, t["p__" + n])
    c = M.paired_bootstrap(loss(prim) - loss(base), day)
    st = status_of(c["mean"], c["ci95"][1], effect)
    notes = []
    for n in models:
        if n not in (base, prim):
            v = M.paired_bootstrap(loss(prim) - loss(n), day)
            notes.append(f"{prim} minus {n} {v['mean']:+.4f} [{v['ci95'][0]:+.4f},{v['ci95'][1]:+.4f}]")
    meta = {"id": eid, "agent": "football", "sport": "nfl", "phase": 2, "title": title, "hypothesis_ids": hyps,
            "task": "binary",
            "dataset": {"sources": ["nflverse schedules/games.csv", "nflverse pbp", "nflverse injuries",
                                    "nflverse snap_counts", "nflverse players"],
                        "n_train": int(df.attrs["n_train"]), "n_val": int((df.split == "val").sum()), "n_test": len(t),
                        "train_period": "2006-2017", "val_period": "2018-2021", "test_period": "2022-2026 (previously seen)"},
            "models": models, "baseline": base, "primary": prim, "status": st,
            "interpretation": (f"Test log-loss difference {prim} minus {base}: {c['mean']:+.4f} "
                               f"[{c['ci95'][0]:+.4f},{c['ci95'][1]:+.4f}], n={c['n']}; minimum effect {effect:+}. "
                               f"{'; '.join(notes)}. {extra_text}"),
            "weaknesses": weak, "next_action": nxt, "run_command": RUN}
    if ablations:
        meta["ablations"] = ablations
    experiment.save(meta, df)
    print(eid, st, meta["interpretation"])


def main():
    g = C.load_games()
    qb = C.qb_logs()
    params, vll, ntried = tune_elo(g, qb)
    print("tuned", params, "val", vll, "evaluations", ntried)
    E = Elo(g, qb)
    d = g.copy()
    d["elo_d"] = E.run(params)
    d["elo_logit"] = d.elo_d * np.log(10) / 400
    d = d.merge(roster_features(g, C.snaps(), C.injuries(g)), on="game_id", how="left")
    isval = (d.season.isin(C.VAL) & d.result.notna() & (d.result != 0)).to_numpy()
    y = (d.result > 0).astype(float).to_numpy()
    res = []
    for name in ("roster_inj", "roster_ol", "roster_both"):
        for c in (0.01, 0.03, 0.1, 0.3, 1.0):
            p = walk_logit(d, SPECS[name], C.VAL, c)
            res.append((M.log_loss(y[isval], p[isval]), name, c))
    _, prim11, cbest = min(res)
    recal = walk_logit(d, [], C.VAL, cbest)
    print("roster val", sorted(res)[:6], "recal", M.log_loss(y[isval], recal[isval]))
    (HERE / "games_config.json").write_text(json.dumps(
        {"elo": params, "val_log_loss_qbelo": vll, "evaluations": ntried, "roster_model": prim11, "C": cbest,
         "roster_val": min(res)[0]}, indent=1))
    if "tune" in sys.argv:
        return

    seasons = C.VAL + C.TEST
    old = experiment.load("NFL-E04")[1]
    full = experiment.load("NFL-E02")[1]
    P = {"qbelo_tuned": prob(d.elo_d.to_numpy())}
    for n, cols in SPECS.items():
        P[n] = walk_logit(d, cols, seasons, cbest)
    P["elo_qb_v1"] = d.game_id.map(old.set_index("event_id").p__elo_qb).to_numpy(float)
    P["logit_full_v1"] = d.game_id.map(full.set_index("event_id").p__logit_full).to_numpy(float)
    P["market"] = devig(d.home_moneyline.to_numpy(float), d.away_moneyline.to_numpy(float))
    keep = d.season.isin(seasons).to_numpy() & d.result.notna().to_numpy() & (d.result != 0).to_numpy()
    for v in P.values():
        keep &= np.isfinite(v)
    n_train = int(((d.season <= 2017) & d.result.notna()).sum())

    def frame(names):
        f = pd.DataFrame({"event_id": d.game_id, "event_time": d.gameday, "season": d.season,
                          "split": np.where(d.season.isin(C.VAL), "val", "test"), "y": y,
                          **{f"p__{n}": P[n] for n in names}})[keep].reset_index(drop=True)
        f.attrs["n_train"] = n_train
        return f

    m = lambda desc, p=None: {"description": desc, "params": p or {}, "complexity": "low"}
    weak = ("Test seasons 2022-2026 were already seen in Phase I. Starting QB is the schedule file's (announced-starter "
            "assumption). About 14 Elo parameters tuned on one 4-season validation window.")
    save("NFL-E10", "Tuned QB-aware Elo vs Phase I QB-Elo", ["NFL-H15"],
         frame(["elo_qb_v1", "qbelo_tuned", "logit_full_v1", "market"]), "elo_qb_v1", "qbelo_tuned", -0.005,
         {"elo_qb_v1": m("Phase I Elo plus QB change (NFL-E04)"),
          "qbelo_tuned": m("QB-aware Elo: draft-position QB priors, adaptive home field, rest, playoff scaling", params),
          "logit_full_v1": m("Phase I full logistic (NFL-E02)"), "market": m("BENCHMARK ONLY: de-vigged closing moneyline")},
         weak, "Use as the game baseline in later experiments.", f"{ntried} validation evaluations.")
    names = ["qbelo_tuned", "qbelo_recal", "roster_inj", "roster_ol", "roster_both", "logit_full_v1", "market"]
    save("NFL-E11", "Roster-aware features (injuries, snaps, offensive line) over tuned QB Elo", ["NFL-H16", "NFL-H17"],
         frame(names), "qbelo_tuned", prim11, -0.003,
         {"qbelo_tuned": m("NFL-E10 model"), "qbelo_recal": m("recalibration of its logit only", {"C": cbest}),
          "roster_inj": m("plus snap-weighted injury absences", {"C": cbest}),
          "roster_ol": m("plus offensive-line injuries and continuity", {"C": cbest}),
          "roster_both": m("plus both groups", {"C": cbest}), "logit_full_v1": m("Phase I full logistic"),
          "market": m("BENCHMARK ONLY")},
         weak + " 2025-26 injury rows have no timestamp. IR players are absent from reports (role decays instead). "
         "Depth charts not used.", "Archive injury reports prospectively.",
         ablations=[{"added": "injury absences", "model": "roster_inj", "note": "vs qbelo_recal"},
                    {"added": "offensive line", "model": "roster_ol", "note": "vs qbelo_recal"}])


if __name__ == "__main__":
    main()
