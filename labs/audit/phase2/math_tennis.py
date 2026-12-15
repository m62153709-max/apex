"""Independent reimplementation of MATH-E22/E23: vectorised iid point->match chain (no lab Markov code), the same
gap-uncertainty mixture, and two stronger comparators (val-fitted Platt map; val-fitted shrinkage of the serve gap).

Inputs: the tennis lab's pre-match serve-point probabilities. `uv run python -m labs.audit.phase2.math_tennis`
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from labs.audit.stats import logloss, cluster_test
from labs.audit.phase2.math_ensemble import compare, fit_pool, lg

PMAX = 66
X, W = np.polynomial.hermite_e.hermegauss(15)
W = W / W.sum()


def hold(p):
    q = 1 - p
    return p ** 4 * (1 + 4 * q + 10 * q * q) + 20 * p ** 3 * q ** 3 * p * p / (p * p + q * q)


def tiebreak(pa, pb, target):
    """P(A wins), A serves first point, order A BB AA BB ..."""
    a, b = pa * (1 - pb), (1 - pa) * pb
    deuce = a / (a + b)
    V = {}
    for total in range(2 * target - 1, -1, -1):
        for i in range(max(0, total - target), min(total, target) + 1):
            j = total - i
            if i == target and j <= target - 2:
                V[i, j] = 1.0
            elif j == target and i <= target - 2:
                V[i, j] = 0.0
            elif i >= target or j >= target:
                continue
            elif i == j == target - 1:
                V[i, j] = deuce
            else:
                p = pa if ((total + 1) // 2) % 2 == 0 else 1 - pb
                V[i, j] = p * V[i + 1, j] + (1 - p) * V[i, j + 1]
    return V[0, 0]


def set_outcomes(pa, pb, a_first, tb):
    """list of (a_won, games, prob array)."""
    ha, hb = hold(pa), hold(pb)
    state = {(0, 0): np.ones_like(pa)}
    out = []
    for total in range(12):
        a_serves = a_first == (total % 2 == 0)
        w = ha if a_serves else 1 - hb
        nxt = {}
        for (i, j), pr in state.items():
            for (ni, nj), q in (((i + 1, j), w), ((i, j + 1), 1 - w)):
                if (ni == 6 and nj <= 4) or (nj == 6 and ni <= 4) or ni == 7 or nj == 7:
                    out.append((ni > nj, ni + nj, pr * q))
                else:
                    nxt[ni, nj] = nxt.get((ni, nj), 0) + pr * q
        state = nxt
    six = state[6, 6]
    t = tiebreak(pa, pb, tb) if a_first else 1 - tiebreak(pb, pa, tb)
    out += [(True, 13, six * t), (False, 13, six * (1 - t))]
    return out


def match(pa, pb, bo, final_tb, games=True):
    """(P(A wins), games pmf [n, PMAX]) for arrays pa, pb with common best_of and final-set tiebreak."""
    need = bo // 2 + 1
    cache = {(f, tb): set_outcomes(pa, pb, f, tb) for f in (True, False) for tb in {7, final_tb}}
    n = len(pa)
    states = {(0, 0, f): np.zeros((n, PMAX)) for f in (True, False)}
    for v in states.values():
        v[:, 0] = 0.5
    pmf, pwin = np.zeros((n, PMAX)), np.zeros(n)
    for _ in range(bo):
        nxt = {}
        for (sa, sb, first), v in states.items():
            tb = final_tb if sa == sb == need - 1 else 7
            for won, g, pr in cache[first, tb]:
                na, nb = sa + won, sb + (not won)
                if need in (na, nb):
                    target = pmf
                    if na == need:
                        pwin += v.sum(1) * pr
                else:
                    key = (na, nb, first ^ bool(g % 2))
                    if key not in nxt:
                        nxt[key] = np.zeros((n, PMAX))
                    target = nxt[key]
                target[:, g:] += v[:, :PMAX - g] * pr[:, None]
        states = nxt
    return pwin, pmf


def predict(f, tau=0.0, shrink=1.0, want_games=True):
    """Match probability and games pmf for every row of f."""
    p, pm = np.zeros(len(f)), np.zeros((len(f), PMAX))
    mean, gap = (f.spa + f.spb).to_numpy() / 2, (f.spa - f.spb).to_numpy() / 2
    nodes = [(0.0, 1.0)] if tau == 0 else list(zip(X, W))
    for (bo, tb), idx in f.groupby(["best_of", "final_tb"]).indices.items():
        for x, w in nodes:
            # delta added to A's point probability and removed from B's, as in the pre-registration
            pa = np.clip(mean[idx] + shrink * gap[idx] + tau * x, 0.30, 0.90)
            pb = np.clip(mean[idx] - shrink * gap[idx] - tau * x, 0.30, 0.90)
            a, b = match(pa, pb, int(bo), int(tb))
            p[idx] += w * a
            pm[idx] += w * b
    return np.clip(p, 1e-6, 1 - 1e-6), pm


def games_loss(pm, g):
    pm = pm / pm.sum(1, keepdims=True)
    g = np.minimum(g, PMAX - 1)
    return -np.log(np.maximum(pm[np.arange(len(g)), g], 1e-12)), (
        (np.cumsum(pm, 1) - (np.arange(PMAX)[None] >= g[:, None])) ** 2).sum(1)


def cmp_loss(d, a, b):
    t = pd.to_datetime(d.event_time, utc=True)
    diff = a - b
    r = cluster_test(diff, t.dt.strftime("%Y-%m-%d"), n_boot=10000)
    w = cluster_test(diff, t.dt.strftime("%G-%V"), n_boot=4000)
    return {"mean": r["mean"], "ci95": [r["lo"], r["hi"]], "p": r["p"], "ci95_week": [w["lo"], w["hi"]]}


def run(tour, eid, gid):
    d = pd.read_parquet(f"artifacts/predictions/{eid}.parquet")
    f = pd.read_parquet(f"data/processed/tennis/{tour}_features.parquet").set_index("event_id").loc[d.event_id]
    f["final_tb"] = np.where((f.level.astype(str) == "G") & (f.season >= 2022), 10, 7)
    v, t = (d.split == "val").to_numpy(), (d.split == "test").to_numpy()
    y = d.y.to_numpy(float)
    games_ids = pd.read_parquet(f"artifacts/predictions/{gid}.parquet")
    games_ids = set(games_ids.event_id[games_ids.split == "test"])
    gm = t & d.event_id.isin(games_ids).to_numpy()
    gv = v & (f.completed.to_numpy(bool) & f.standard.to_numpy(bool))
    yg = f.games.to_numpy().astype(int)

    taus = np.round(np.arange(0, 0.1001, 0.005), 3)
    shr = np.round(np.arange(0.4, 1.201, 0.025), 3)
    fv = f[v]
    tau_val = {float(k): float(logloss(y[v], predict(fv, tau=k)[0]).mean()) for k in taus}
    shr_val = {float(k): float(logloss(y[v], predict(fv, shrink=k)[0]).mean()) for k in shr}
    tau, k = min(tau_val, key=tau_val.get), min(shr_val, key=shr_val.get)
    # games-distribution comparators tuned on the games objective (the strongest fair alternative)
    fg = f[gv]
    k_g = min((float(s) for s in shr), key=lambda s: games_loss(predict(fg, shrink=s)[1], yg[gv])[0].mean())

    p0, pm0 = predict(f)
    pu, pmu = predict(f, tau=tau)
    pk, pmk = predict(f, shrink=k)
    _, pmg = predict(f, shrink=k_g)
    w = fit_pool(lg(p0[v])[:, None], y[v])
    pp = 1 / (1 + np.exp(-w[0] * lg(p0)))
    dt = d[t]
    lab = d.p__markov_uncertain.to_numpy()
    out = {"tau": tau, "val_curve_min": tau_val[tau], "shrink_match": k, "shrink_games": k_g, "platt_slope": float(w[0]),
           "max_abs_diff_point": float(np.abs(p0 - d.p__markov_point.to_numpy()).max()),
           "max_abs_diff_uncertain_at_lab_tau": float(np.abs(predict(f, tau=json.loads(open(
               f"research/experiments/{eid}.json").read())["models"]["markov_uncertain"]["params"]["tau"])[0] - lab).max()),
           "test_log_loss": {n: float(logloss(y[t], q[t]).mean()) for n, q in
                             (("point", p0), ("uncertain", pu), ("platt", pp), ("gap_shrink", pk))},
           "uncertain_vs_point": compare(dt, pu[t], p0[t]),
           "uncertain_vs_platt": compare(dt, pu[t], pp[t]),
           "uncertain_vs_gap_shrink": compare(dt, pu[t], pk[t]),
           "uncertain_vs_lab_train_recal": compare(dt, pu[t], d.p__lab_markov_recal.to_numpy()[t])}
    dg = d[gm]
    L = {n: games_loss(q[gm], yg[gm]) for n, q in (("point", pm0), ("uncertain", pmu), ("shrink_match", pmk),
                                                   ("shrink_games", pmg))}
    # simplest strong baseline for totals: empirical games distribution by surface and best_of, pre-test seasons only
    full = pd.read_parquet(f"data/processed/tennis/{tour}_features.parquet")
    hist = full[full.completed & full.standard & (full.season >= 2005) & (full.season < f.season[t].min())]
    emp = {key: np.bincount(np.minimum(h.games.to_numpy().astype(int), PMAX - 1), minlength=PMAX) + 1e-3
           for key, h in hist.groupby(["surface", "best_of"])}
    fb = {key: np.bincount(np.minimum(h.games.to_numpy().astype(int), PMAX - 1), minlength=PMAX) + 1e-3
          for key, h in hist.groupby("best_of")}
    pe = np.array([emp.get((s_, b), fb[b]) for s_, b in zip(f.surface, f.best_of)], float)
    L["lookup"] = games_loss(pe[gm], yg[gm])
    out["games_n"] = int(gm.sum())
    out["games_log_score"] = {n: float(a.mean()) for n, (a, _) in L.items()}
    out["games_crps"] = {n: float(b.mean()) for n, (_, b) in L.items()}
    for n in ("point", "shrink_match", "shrink_games", "lookup"):
        out[f"games_logscore_uncertain_vs_{n}"] = cmp_loss(dg, L["uncertain"][0], L[n][0])
        out[f"games_crps_uncertain_vs_{n}"] = cmp_loss(dg, L["uncertain"][1], L[n][1])
    return out


def main():
    out = {t: run(t, e, g) for t, e, g in (("atp", "MATH-E22", "TEN-E05"), ("wta", "MATH-E23", "TEN-E06"))}
    Path("labs/audit/phase2/math_tennis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
