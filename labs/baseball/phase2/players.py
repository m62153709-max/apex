"""Player-game distributions: MLB-E08 (SP strikeouts), E09-E11 (pre-lineup batter stats), E12-E14 (actual lineup),
E19 (team hits: game simulation vs independent convolution)."""
import json
import pickle

import numpy as np
import pandas as pd

from apex import SEED, experiment
from labs.baseball.common import OUT
from labs.baseball.games import ATTR
from labs.baseball.phase2 import data as D
from labs.baseball.phase2 import participation as P
from labs.baseball.phase2 import workload as W
from labs.baseball.phase2.pamodel import SRC, PAModel  # noqa: F401 (needed to unpickle)
from labs.baseball.phase2.rates import Rates, inv, lo

MODELS = ("log5", "multinom", "multinom_no_statcast", "gbm", "batter_only")
STATS = {"hits": ("b_h", np.array([0, 0, 0, 1, 1, 1, 1]), 8),
         "walks": ("b_w", np.array([0, 0, 1, 0, 0, 0, 0]), 6),
         "tb": ("tb", np.array([0, 0, 0, 1, 2, 3, 4]), 17)}
NODES, WEIGHTS = np.polynomial.hermite_e.hermegauss(9)
WEIGHTS = WEIGHTS / WEIGHTS.sum()
S_GRID = (0.0, 0.1, 0.2, 0.3)
NSIM = 2000


def step_pmf(p, values, K):
    """Per-PA pmf of the stat contribution (n x max value+1)."""
    out = np.zeros((len(p), values.max() + 1))
    for c, v in enumerate(values):
        out[:, v] += p[:, c]
    return out


def add_pa(cur, step):
    K = cur.shape[1]
    new = np.zeros_like(cur)
    for v in range(step.shape[1]):
        if v == 0:
            new += cur * step[:, :1]
        else:
            new[:, v:] += cur[:, :-v] * step[:, v:v + 1]
            new[:, -1] += cur[:, -v:].sum(1) * step[:, v]  # tail stays in the top bin
    return new


def stat_pmf(steps, Pn, values, K):
    """steps: list of (n x 7) per-PA probabilities for PA 1..7; Pn: (n x 8) pmf of PA count."""
    cur = np.zeros((len(Pn), K))
    cur[:, 0] = 1
    acc = Pn[:, :1] * cur
    for k, p in enumerate(steps, start=1):
        cur = add_pa(cur, step_pmf(p, values, K))
        acc += Pn[:, k:k + 1] * cur
    return (acc / acc.sum(1, keepdims=True)).astype("float32")


def strikeout_pmf(pj, bfpmf, s, K=20):
    """pj: (n x MAXBF) K probability for the j-th batter faced; bfpmf: (n x MAXBF+1); s: logit random effect sd."""
    out = np.zeros((len(pj), K))
    z = lo(pj)
    nodes = [(0.0, 1.0)] if s == 0 else list(zip(NODES, WEIGHTS))
    for node, w in nodes:
        q = inv(z + s * node)
        cur = np.zeros((len(pj), K))
        cur[:, 0] = 1
        acc = bfpmf[:, :1] * cur
        for j in range(pj.shape[1]):
            new = cur * (1 - q[:, j:j + 1])
            new[:, 1:] += cur[:, :-1] * q[:, j:j + 1]
            new[:, -1] += cur[:, -1] * q[:, j]
            cur = new
            acc += bfpmf[:, j + 1:j + 2] * cur
        out += w * acc
    return out / out.sum(1, keepdims=True)


def scale_reach(p, e):
    """Multiply the odds of every non-strikeout, non-out class by exp(e)."""
    w = p.copy()
    w[..., 2:] *= np.exp(e)
    return w / w.sum(-1, keepdims=True)


# ------------------------------------------------------------------ game simulation
def transitions(pa):
    d = pa[pa.season.between(2016, 2021)]
    pre = d.br1_pre.notna() * 1 + d.br2_pre.notna() * 2 + d.br3_pre.notna() * 4
    post = d.br1_post.notna() * 1 + d.br2_post.notna() * 2 + d.br3_post.notna() * 4
    s = (d.outs_pre.astype(int) * 8 + pre).to_numpy()
    o = d.outs_post.astype(int).to_numpy()
    s2 = np.where(o >= 3, 24, np.minimum(o, 2) * 8 + post.to_numpy())
    T = np.zeros((D.C, 24, 25))
    np.add.at(T, (d.cls.to_numpy(), s, s2), 1)
    T /= np.maximum(T.sum(2, keepdims=True), 1)
    outs = (d.outs_post - d.outs_pre)[d.home == 1].groupby(d.gid[d.home == 1]).sum()
    return T, float((outs <= 24).mean())  # share of games in which the home side bats only 8 innings


def simulate_hits(probs, home, T, p8, s, nsim=NSIM, seed=SEED, chunk=250, K=31):
    """probs: (G x 9 slots x 6 cycles x 7). Returns (G x K) pmf of team hits."""
    rng = np.random.default_rng(seed)
    keys = np.arange(D.C * 24)
    cum = np.cumsum(T.reshape(D.C * 24, 25), 1)
    cum[:, -1] = 1.0
    flat = (cum + keys[:, None]).ravel()
    out = np.zeros((len(probs), K))
    for i in range(0, len(probs), chunk):
        p = probs[i:i + chunk]
        g = len(p)
        e = s * rng.standard_normal((g, nsim)) if s else None
        innings = np.where((home[i:i + chunk][:, None] == 1) & (rng.random((g, nsim)) < p8), 8, 9).ravel()
        state = np.zeros(g * nsim, np.int64)
        done_inn = np.zeros(g * nsim, np.int64)
        hits = np.zeros(g * nsim, np.int64)
        alive = np.arange(g * nsim)
        gi = np.repeat(np.arange(g), nsim)
        j = 0
        while len(alive):
            slot, cyc = j % 9, min(j // 9, 5)
            base = p[gi[alive], slot, cyc]
            if s:
                base = scale_reach(base, e.ravel()[alive][:, None])
            u = rng.random(len(alive))[:, None]
            ev = np.minimum((u > np.cumsum(base, 1)).sum(1), D.C - 1)
            key = ev * 24 + state[alive]
            nxt = np.searchsorted(flat, rng.random(len(alive)) + key) - key * 25
            nxt = np.minimum(nxt, 24)
            hits[alive] += ev >= 3
            over = nxt == 24
            done_inn[alive] += over
            state[alive] = np.where(over, 0, nxt)
            alive = alive[done_inn[alive] < innings[alive]]
            j += 1
        h = np.minimum(hits, K - 1).reshape(g, nsim)
        for a in range(g):
            out[i + a] = np.bincount(h[a], minlength=K) / nsim
    return out


def independent_hits(probs, Pn, s, K=31):
    """Convolution of nine independent lineup slots, optionally sharing one game effect (sd s)."""
    g = len(probs)
    nodes = [(0.0, 1.0)] if s == 0 else list(zip(NODES, WEIGHTS))
    total = np.zeros((g, K))
    for node, w in nodes:
        acc = np.zeros((g, K))
        acc[:, 0] = 1
        for slot in range(9):
            steps = [scale_reach(probs[:, slot, min(k, 5)], s * node) for k in range(7)]
            sp = stat_pmf(steps, Pn[:, slot], STATS["hits"][1], 8).astype(float)
            acc = add_pa(acc, sp)
        total += w * acc
    return total / total.sum(1, keepdims=True)


# ------------------------------------------------------------------ main
def main():
    with open(D.OUT2 / "pamodel.pkl", "rb") as f:
        saved = pickle.load(f)
    model = saved["model"]
    pa = D.plate_appearances()
    R = Rates(pa, D.statcast_daily())
    R.params = saved["params"]
    g, bat, people = D.games(), D.batting(), D.players()
    throw, side = people.throw.to_dict(), people.bat.to_dict()
    tg = P.team_games(g)

    # ---- workload
    opp_rates = W.team_rates(pa)
    st = W.starts_table(tg, pa)
    bf_ewma, bf_ml, wl_params = W.fit(st, opp_rates)
    st[["gid", "team", "pitcher", "season", "day", "mu_ewma", "mu_ml", "bf"]].to_parquet(D.OUT2 / "starts.parquet")
    st_ix = pd.Series(np.arange(len(st)), index=pd.MultiIndex.from_frame(st[["gid", "team"]]))
    print("workload", wl_params, flush=True)

    # ---- participation
    c = P.candidates(tg, bat, throw)
    info = tg.set_index(["gid", "team"])[["date", "day", "season", "number", "site", "opp", "home", "own_sp", "opp_sp"]]
    c = c.join(info, on=["gid", "team"])
    p_start, start_model, start_scores = P.fit_start(c, D.split_of(c.season))
    c["p_start"] = p_start
    print("p_start", start_model, start_scores, "rows", len(c), flush=True)

    act = bat[(bat.b_seq == 1) & (bat.b_lp >= 1)][["gid", "team", "id", "b_lp"]].rename(columns={"b_lp": "act_slot"})
    act = act.join(info, on=["gid", "team"], how="inner")
    U = c.merge(act[["gid", "team", "id", "act_slot"]], on=["gid", "team", "id"], how="outer")
    U = U.drop(columns=list(info.columns)).join(info, on=["gid", "team"])
    # pitchers who bat (pre-2022 National League) only count in the lineup table
    U["pit_bat"] = (U.id == U.own_sp).astype(int)
    U = U.merge(bat[["gid", "team", "id", "b_pa", "b_h", "b_w", "tb"]], on=["gid", "team", "id"], how="left", validate="m:1")
    U[["b_pa", "b_h", "b_w", "tb"]] = U[["b_pa", "b_h", "b_w", "tb"]].fillna(0).astype(int)

    feats = pd.read_parquet(OUT / "game_features.parquet").set_index("gid")
    h = U.home == 1
    U["off"] = np.where(h, U.gid.map(feats.h_off), U.gid.map(feats.a_off))
    U["opp_ra"] = np.where(h, U.gid.map(feats.a_sp_ra), U.gid.map(feats.h_sp_ra))
    U[["off", "opp_ra"]] = U[["off", "opp_ra"]].fillna(1.0)
    split = D.split_of(U.season)

    starter = U.act_slot.notna().to_numpy()
    n_pa = U.b_pa.to_numpy()
    pa_count = P.fit_pa_count(U.act_slot.fillna(5).to_numpy(), U.home.to_numpy(), U.off.to_numpy(),
                              U.opp_ra.to_numpy(), n_pa, starter & (split == "train") & (U.pit_bat == 0).to_numpy())
    cand = U.p_start.notna().to_numpy()
    bench = P.bench_table(U.p_start.fillna(0).to_numpy(), starter.astype(int), n_pa, cand & (split == "train"))

    keep = (split == "val") | (split == "test")
    cover = float((cand & starter & keep).sum() / (starter & keep & (U.pit_bat == 0)).sum())
    found = st_ix.reindex(pd.MultiIndex.from_arrays([U.gid, U.opp])).notna().to_numpy()
    print("rows dropped for lack of an opposing-starter record", int((keep & ~found).sum()), "of", int(keep.sum()),
          flush=True)
    keep &= found
    U = U[keep].reset_index(drop=True)
    split = D.split_of(U.season)
    starter, cand = U.act_slot.notna().to_numpy(), U.p_start.notna().to_numpy()
    print("scored rows", len(U), "candidate coverage of actual starters", cover, flush=True)

    # ---- per-PA probabilities: vs starter (times through 1..3) and vs bullpen by hand
    opp_hand = U.opp_sp.map(throw).where(lambda x: x.isin(["L", "R"]), "R")
    bside = U.id.map(side).fillna("R")

    def query(pitcher, pithand, tto, is_sp):
        ph = pd.Series(pithand, index=U.index) if isinstance(pithand, str) else pithand
        bh = pd.Series(np.where(bside == "B", np.where(ph == "R", "L", "R"), np.where(bside == "L", "L", "R")))
        return pd.DataFrame({"day": U.day, "season": U.season, "site": U.site, "batter": U.id, "pitcher": pitcher,
                             "bathand": bh, "pithand": ph, "pit_bat": U.pit_bat, "tto": tto, "is_sp": is_sp,
                             "home": U.home})

    probs = {}
    for name, q in (("t1", query(U.opp_sp, opp_hand, 1, 1)), ("t2", query(U.opp_sp, opp_hand, 2, 1)),
                    ("t3", query(U.opp_sp, opp_hand, 3, 1)), ("bpR", query("bp:" + U.opp, "R", 1, 0)),
                    ("bpL", query("bp:" + U.opp, "L", 1, 0))):
        probs[name] = model.predict(R, q)
        print("probs", name, flush=True)
    rel = pa[pa.is_sp == 0]
    share = D.asof(rel.pitteam.to_numpy(object), rel.day.to_numpy(),
                   np.column_stack([rel.pithand == "L", np.ones(len(rel))]), U.opp.to_numpy(object), U.day.to_numpy(),
                   60.0)
    lshare = ((share[:, 0] + 100 * 0.27) / (share[:, 1] + 100))[:, None]
    for m in MODELS:
        probs.setdefault("bp", {})[m] = (1 - lshare) * probs["bpR"][m] + lshare * probs["bpL"][m]
    del probs["bpR"], probs["bpL"]

    opp_start = st_ix.reindex(pd.MultiIndex.from_arrays([U.gid, U.opp])).to_numpy()
    assert np.isfinite(opp_start).all()
    opp_start = opp_start.astype(int)
    sf = 1 - np.cumsum(bf_ml, 1)  # sf[:, j] = P(BF > j)

    def pa_steps(model_name, slot):
        """Mixture of starter and bullpen probabilities for each of the batter's PAs 1..7."""
        out = []
        for k in range(1, 8):
            idx = np.clip(np.rint(slot).astype(int) + 9 * (k - 1), 1, W.MAXBF)
            w = sf[opp_start, idx - 1][:, None]
            out.append(w * probs[f"t{min(k, 3)}"][model_name] + (1 - w) * probs["bp"][model_name])
        return out

    # ---- PA-count distributions
    pslot = np.clip(np.rint(U.slot.fillna(U.act_slot).to_numpy()), 1, 9)
    aslot = U.act_slot.fillna(5).to_numpy()
    home, off, ora = U.home.to_numpy(), U.off.to_numpy(), U.opp_ra.to_numpy()
    given_start = pa_count(pslot, home, off, ora)
    given_bench = bench(U.p_start.fillna(0).to_numpy())

    def unconditional(p):
        return p[:, None] * given_start + (1 - p[:, None]) * given_bench

    Pn_pre = unconditional(U.p_start.fillna(0).to_numpy())
    Pn_naive = unconditional(U.share10.fillna(0).to_numpy())
    Pn_post = pa_count(aslot, home, off, ora)

    # a suspended game resumed after a trade lists one player for both teams; keep both rows under distinct ids
    eid = U.gid + ":" + U.id
    eid = eid.where(~eid.duplicated(keep=False), eid + ":" + U.team)
    print("player rows listed for both teams of a game", int(U.duplicated(["gid", "id"], keep=False).sum()), flush=True)
    base_frame = pd.DataFrame({"event_id": eid, "event_time": U.date, "season": U.season, "split": split})
    pre_rows, post_rows = cand, starter
    weaknesses = ("Test seasons 2024-2026 were seen in Phase I. No injury list, transaction or lineup-card feed: "
                  "players returning after missing 15 team games are not candidates and trades appear only after the "
                  "first game. Opposing starter assumed announced. PAs treated as independent within a game.")
    ids = {("hits", False): ("MLB-E09", "MLB-H17"), ("walks", False): ("MLB-E10", "MLB-H17"),
           ("tb", False): ("MLB-E11", "MLB-H17"), ("hits", True): ("MLB-E12", "MLB-H18"),
           ("walks", True): ("MLB-E13", "MLB-H18"), ("tb", True): ("MLB-E14", "MLB-H18")}
    for post in (False, True):
        rows = post_rows if post else pre_rows
        slot = aslot if post else pslot
        Pn = Pn_post if post else Pn_pre
        steps = {m: [s[rows] for s in pa_steps(m, slot)] for m in MODELS}
        for stat, (col, values, K) in STATS.items():
            exp_id, hyp = ids[(stat, post)]
            out = base_frame[rows].copy()
            out["y"] = np.minimum(U[col].to_numpy()[rows], K - 1).astype(float)
            for m in MODELS:
                out[f"pmf__{m}"] = list(stat_pmf(steps[m], Pn[rows], values, K))
            if not post:
                out["pmf__naive_participation"] = list(stat_pmf(steps["multinom"], Pn_naive[rows], values, K))
            names = [c_[5:] for c_ in out.columns if c_.startswith("pmf__")]
            desc = {"log5": "tuned shrunk split rates, log5, park (baseline)",
                    "multinom": "multinomial logit PA model with Statcast quality",
                    "multinom_no_statcast": "ablation: no Statcast features", "gbm": "multiclass boosting PA model",
                    "batter_only": "ablation: shrunk batter rates and park, ignores the pitcher",
                    "naive_participation": "ablation: p(start) = share of last 10 team games started"}
            sp = out.split
            label = ("labelled post-lineup: conditional on starting, actual slot" if post else
                     "pre-lineup and unconditional: p(start) from previous games; 0 if absent")
            experiment.save({
                "id": exp_id, "phase": 2, "agent": "apex-baseball", "sport": "mlb",
                "title": f"Batter {stat} per game ({'actual lineup' if post else 'pre-lineup, unconditional'})",
                "hypothesis_ids": [hyp], "task": "count",
                "dataset": {"sources": SRC, "attribution": ATTR, "n_train": int((D.split_of(pa.season) == "train").sum()),
                            "n_val": int((sp == "val").sum()), "n_test": int((sp == "test").sum()),
                            "train_period": "2016-2021", "val_period": "2022-2023", "test_period": "2024-2026",
                            "conditioning": label, "candidate_coverage_of_starters": cover},
                "models": {n: {"description": desc[n], "complexity": "high" if n == "gbm" else "medium",
                               "params": {"p_start": start_model, "workload": wl_params}} for n in names},
                "baseline": "log5", "primary": "multinom",
                "ablations": [{"removed": "statcast", "model": "multinom_no_statcast", "note": ""},
                              {"removed": "pitcher", "model": "batter_only", "note": ""}]
                             + ([] if post else [{"removed": "participation model", "model": "naive_participation",
                                                  "note": ""}]),
                "status": "Preliminary", "interpretation": label, "weaknesses": weaknesses,
                "next_action": "Injury-list and posted-lineup archive; prospective 2027 test.",
                "run_command": "uv run python -m labs.baseball.phase2.pamodel && "
                               "uv run python -m labs.baseball.phase2.players"}, out)
            print("saved", exp_id, flush=True)

    # participation diagnostics (validation and test)
    diag = {}
    for s_ in ("val", "test"):
        m = cand & (split == s_)
        y = starter[m].astype(float)
        for name, p in (("model", U.p_start.to_numpy()[m]), ("share_last10", U.share10.to_numpy()[m])):
            p = np.clip(p, 0.01, 0.99)
            diag[f"{s_}_{name}"] = {"n": int(m.sum()), "brier": float(np.mean((p - y) ** 2)),
                                    "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))}

    # ---- E08 starting pitcher strikeouts
    sv = st[D.split_of(st.season) != "train"]
    sv = sv[sv.season >= 2022].copy()
    ix = sv.index.to_numpy()
    n = len(sv)
    cu = U[U.p_start.notna()].sort_values(["gid", "team", "p_start"], ascending=[True, True, False])
    top = cu.groupby(["gid", "team"]).head(9)
    proj = {k: d.sort_values("slot").index.to_numpy() for k, d in top.groupby(["gid", "team"])}
    actual = {k: d.sort_values("act_slot").index.to_numpy()
              for k, d in U[U.act_slot.notna()].groupby(["gid", "team"])}

    def lineup_index(table):
        out = np.zeros((n, 9), int)
        ok = np.zeros(n, bool)
        for i, r in enumerate(sv.itertuples()):
            v = table.get((r.gid, r.opp))
            if v is not None and len(v):
                out[i], ok[i] = v[np.arange(9) % len(v)], True
        return out, ok

    pidx, pok = lineup_index(proj)
    aidx, aok = lineup_index(actual)
    good = pok & aok
    sv, ix, pidx, aidx, n = sv[good], ix[good], pidx[good], aidx[good], int(good.sum())
    j = np.arange(W.MAXBF)
    slot_of, tto_of = j % 9, np.minimum(j // 9 + 1, 3)

    def kprob(m, idx):
        out = np.zeros((n, W.MAXBF))
        for t in (1, 2, 3):
            cols = j[tto_of == t]
            out[:, cols] = probs[f"t{t}"][m][idx[:, slot_of[cols]], 1]
        return out

    # baseline: shrunk pitcher K/BF, log5 against the opposing team's strikeout rate
    hand_p = sv.pitcher.map(throw).where(lambda x: x.isin(["L", "R"]), "R")
    gq = pd.DataFrame({"day": sv.day, "season": sv.season, "site": sv.site, "batter": "__generic__",
                       "pitcher": sv.pitcher, "bathand": "R", "pithand": hand_p, "pit_bat": 0, "tto": 1, "is_sp": 1,
                       "home": 1 - sv.home}).reset_index(drop=True)
    r = R.rates(gq)
    opp_k, _ = opp_rates(sv.opp.to_numpy(object), sv.day.to_numpy())
    park = R.park_adj(gq)[:, 1]
    pk = inv(lo(r["pit_o"][:, 1]) + lo(opp_k) - lo(r["L"][:, 1])) * np.exp(model.park_weight * park)
    flat_k = np.repeat(pk[:, None], W.MAXBF, 1)
    variants = {"rate_x_bf": (flat_k, bf_ewma), "rate_x_mlbf": (flat_k, bf_ml),
                "log5_lineup": (kprob("log5", pidx), bf_ml), "multinom_lineup": (kprob("multinom", pidx), bf_ml),
                "multinom_lineup_ewmabf": (kprob("multinom", pidx), bf_ewma),
                "multinom_no_statcast": (kprob("multinom_no_statcast", pidx), bf_ml),
                "gbm_lineup": (kprob("gbm", pidx), bf_ml),
                "multinom_actual_lineup": (kprob("multinom", aidx), bf_ml)}
    sp = D.split_of(sv.season)
    y = np.minimum(sv.k.to_numpy(), 19).astype(float)
    out = pd.DataFrame({"event_id": sv.gid + ":" + sv.pitcher, "event_time": sv.date, "season": sv.season,
                        "split": sp, "y": y})
    sds = {}
    va = sp == "val"
    for name, (pj, bfp) in variants.items():
        bfv = bfp[ix]
        scores = {s: W.crps(strikeout_pmf(pj[va], bfv[va], s), y[va].astype(int)) for s in (0.0, 0.1, 0.2, 0.3, 0.4)}
        sds[name] = min(scores, key=scores.get)
        out[f"pmf__{name}"] = list(strikeout_pmf(pj, bfv, sds[name]).astype("float32"))
    desc = {"rate_x_bf": "shrunk pitcher K/BF x opposing team (log5) x tuned EWMA batters faced",
            "rate_x_mlbf": "same rate, boosted workload model",
            "log5_lineup": "tuned log5 per projected batter, boosted workload",
            "multinom_lineup": "multinomial PA model per projected batter, boosted workload",
            "multinom_lineup_ewmabf": "multinomial PA model, EWMA workload",
            "multinom_no_statcast": "ablation: no Statcast", "gbm_lineup": "boosted PA model",
            "multinom_actual_lineup": "LABELLED post-lineup: actual opposing lineup"}
    experiment.save({
        "id": "MLB-E08", "phase": 2, "agent": "apex-baseball", "sport": "mlb",
        "title": "Starting pitcher strikeouts: workload x matchup distribution",
        "hypothesis_ids": ["MLB-H19", "MLB-H20"], "task": "count",
        "dataset": {"sources": SRC, "attribution": ATTR, "n_train": int((D.split_of(st.season) == "train").sum()),
                    "n_val": int(va.sum()), "n_test": int((sp == "test").sum()), "train_period": "2016-2021",
                    "val_period": "2022-2023", "test_period": "2024-2026",
                    "conditioning": "conditional on starting (actual starter stands in for announced probable)"},
        "models": {k: {"description": v, "complexity": "low" if k.startswith("rate") else "medium",
                       "params": {"game_effect_sd": sds[k], "workload": wl_params}} for k, v in desc.items()},
        "baseline": "rate_x_bf", "primary": "multinom_lineup",
        "ablations": [{"removed": "workload model", "model": "multinom_lineup_ewmabf", "note": ""},
                      {"added": "workload model only", "model": "rate_x_mlbf", "note": ""},
                      {"removed": "statcast", "model": "multinom_no_statcast", "note": ""},
                      {"added": "actual lineup (labelled)", "model": "multinom_actual_lineup", "note": ""}],
        "status": "Preliminary", "interpretation": "Conditional on starting; projected opposing lineup.",
        "weaknesses": "Test seasons seen in Phase I. Late scratches and announced-opener information absent; the "
                      "actual starter stands in for the probable. No pitch-count limits or injury news.",
        "next_action": "Archive probable pitchers; prospective 2027 test.",
        "run_command": "uv run python -m labs.baseball.phase2.pamodel && "
                       "uv run python -m labs.baseball.phase2.players"}, out)
    print("saved E08", sds, flush=True)

    # ---- E19 team hits: simulation vs independent slots
    teams = [(k, v) for k, v in actual.items() if len(v) == 9 and list(U.act_slot.to_numpy()[v]) == list(range(1, 10))]
    idx = np.array([v for _, v in teams])
    first = idx[:, 0]
    mix = np.zeros((len(U), 6, D.C))
    for k in range(6):
        ind = np.clip(np.rint(aslot).astype(int) + 9 * k, 1, W.MAXBF)
        w = sf[opp_start, ind - 1][:, None]
        mix[:, k] = w * probs[f"t{min(k + 1, 3)}"]["multinom"] + (1 - w) * probs["bp"]["multinom"]
    tp = mix[idx]
    tp /= tp.sum(-1, keepdims=True)
    # PA per lineup SLOT (starter plus substitutes), so the independent baseline counts the same hits as the target
    slot_pa = pa.groupby(["gid", "batteam", "lp"]).size()
    n_slot = slot_pa.reindex(pd.MultiIndex.from_arrays([U.gid, U.team, aslot.astype(int)])).fillna(0).to_numpy()
    act_all = act[D.split_of(act.season) == "train"]
    gf = feats.reindex(act_all.gid)
    ah = act_all.home.to_numpy() == 1
    n_tr = slot_pa.reindex(pd.MultiIndex.from_arrays([act_all.gid, act_all.team, act_all.act_slot])).fillna(0)
    slot_model = P.fit_pa_count(act_all.act_slot.to_numpy(), ah.astype(int),
                                np.nan_to_num(np.where(ah, gf.h_off, gf.a_off), nan=1.0),
                                np.nan_to_num(np.where(ah, gf.a_sp_ra, gf.h_sp_ra), nan=1.0), n_tr.to_numpy(),
                                np.ones(len(act_all), bool))
    Pn = slot_model(aslot, home, off, ora)[idx]
    print("mean slot PA actual/model", float(n_slot[idx].mean()), float((Pn @ np.arange(8)).mean()), flush=True)
    T, p8 = transitions(pa)
    keys = pd.MultiIndex.from_tuples([k for k, _ in teams])
    hits = bat.groupby(["gid", "team"]).b_h.sum().reindex(keys).to_numpy()
    tsplit = split[first]
    va = tsplit == "val"
    yv = np.minimum(hits, 30).astype(int)
    th = U.home.to_numpy()[first]

    def tune(fn):
        sc = {s: W.crps(fn(s), yv[va]) for s in S_GRID}
        return min(sc, key=sc.get), sc

    s_sim, sc_sim = tune(lambda s: simulate_hits(tp[va], th[va], T, p8, s))
    s_ind, sc_ind = tune(lambda s: independent_hits(tp[va], Pn[va], s))
    print("sim s", sc_sim, "independent s", sc_ind, flush=True)
    preds = {"independent": independent_hits(tp, Pn, 0.0), "independent_shared_effect": independent_hits(tp, Pn, s_ind),
             "simulation": simulate_hits(tp, th, T, p8, s_sim), "simulation_no_effect": simulate_hits(tp, th, T, p8, 0.0)}
    out = pd.DataFrame({"event_id": [f"{a}:{b}" for a, b in keys], "event_time": U.date.to_numpy()[first],
                        "season": U.season.to_numpy()[first], "split": tsplit, "y": yv.astype(float)})
    for name, pmf in preds.items():
        out[f"pmf__{name}"] = list(pmf.astype("float32"))
    desc = {"independent": "convolution of nine independent lineup slots (baseline)",
            "independent_shared_effect": "same with a shared game effect", "simulation": "base-out game simulation "
            "with shared game effect", "simulation_no_effect": "base-out game simulation, no game effect"}
    experiment.save({
        "id": "MLB-E19", "phase": 2, "agent": "apex-baseball", "sport": "mlb",
        "title": "Team hits: correlated game simulation vs independent player distributions (actual lineup)",
        "hypothesis_ids": ["MLB-H21"], "task": "count",
        "dataset": {"sources": SRC, "attribution": ATTR, "n_train": 0, "n_val": int(va.sum()),
                    "n_test": int((tsplit == "test").sum()), "train_period": "2016-2021 (transitions)",
                    "val_period": "2022-2023", "test_period": "2024-2026", "conditioning": "actual lineup"},
        "models": {k: {"description": v, "complexity": "medium", "params": {
            "game_effect_sd": s_sim if k == "simulation" else s_ind if k == "independent_shared_effect" else 0.0,
            "simulations": NSIM, "home_8_innings_share": p8}} for k, v in desc.items()},
        "baseline": "independent", "primary": "simulation",
        "ablations": [{"removed": "shared game effect", "model": "simulation_no_effect", "note": ""}],
        "status": "Preliminary", "interpretation": "Does base-out dependence improve the team total?",
        "weaknesses": "Conditional on the actual lineup. Extra innings, walk-offs, steals and pinch hitters are "
                      "not simulated explicitly. Test seasons seen in Phase I.",
        "next_action": "Joint two-team simulation with score-dependent innings.",
        "run_command": "uv run python -m labs.baseball.phase2.pamodel && "
                       "uv run python -m labs.baseball.phase2.players"}, out)

    json.dump({"workload": wl_params, "p_start_model": start_model, "p_start_val_scores": start_scores,
               "participation": diag, "coverage": cover, "home_8": p8},
              open(D.OUT2 / "players_info.json", "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
