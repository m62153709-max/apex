"""Phase IV step 1: refit the frozen MLB-E25 `dyn_full` (same code path, same hp.json), keep the fixed effects W1 and per-day
posterior state snapshots so the simulator can read any player's state as of any date.
  uv run python -m apex.resources run --name mlb_p4_build -- uv run python -m labs.baseball.phase4.build
Outputs in data/processed/mlb_p4/: W1.npy, design_names.json, states_b.npz, states_p.npz, lg_day.npy, check.json (consistency with saved P_dyn_full).
"""
import json
import time

import numpy as np
import pandas as pd

from apex import PROCESSED
from labs.baseball.phase2 import data as D
from labs.baseball.phase3 import dynpa as Y
from labs.baseball.phase3.run_e25 import Ctx, hp_arrays, W as W3, log

OUT4 = PROCESSED / "mlb_p4"
OUT4.mkdir(parents=True, exist_ok=True)


def run_filter_snap(ix, off, v0b, v0p, qb, qp, kappa):
    """Copy of dynpa.run_filter (two-sided, non-binary) that also records post-update states per (entity, day)."""
    n, nch = off.shape
    nb, npit = len(ix.bu), len(ix.pu)
    mb, vb = np.zeros((nb, nch)), np.tile(v0b, (nb, 1))
    msb, vsb = np.zeros((nb * 2, nch)), np.tile(kappa * v0b, (nb * 2, 1))
    mp, vp = np.zeros((npit, nch)), np.tile(v0p, (npit, 1))
    msp, vsp = np.zeros((npit * 2, nch)), np.tile(kappa * v0p, (npit * 2, 1))
    lb, lp = np.full(nb, -1), np.full(npit, -1)
    lsb, lsp = np.full(nb * 2, -1), np.full(npit * 2, -1)
    Ab, Ap = np.zeros((n, nch)), np.zeros((n, nch))
    recb, recp = [], []

    def drift(v, last, idx, day, q):
        u = np.unique(idx)
        gap = np.where(last[u] >= 0, day - last[u], 0)
        v[u] += q[None, :] * gap[:, None]
        last[u] = day

    def step(eta, y):
        P = Y.probs(eta)
        Yc = np.zeros((len(y), Y.C))
        Yc[np.arange(len(y)), y] = 1
        return Yc[:, 1:] - P[:, 1:], P[:, 1:] * (1 - P[:, 1:])

    def snap(m, ms, v, vs, last, lasts, q, ent, day):
        e = np.unique(ent)
        i0, i1 = e * 2, e * 2 + 1
        g = lambda vv, ll, idx: vv[idx] + q[None, :] * np.where(ll[idx] >= 0, day - ll[idx], 0)[:, None]
        rows = np.hstack([m[e], ms[i0], ms[i1], g(v, last, e), g(vs, lasts, i0), g(vs, lasts, i1)])
        return e, rows.astype(np.float32)

    for d in range(len(ix.starts) - 1):
        a, b_ = ix.starts[d], ix.starts[d + 1]
        if a == b_:
            continue
        sl = slice(a, b_)
        ib, ip, ibs, ips = ix.b[sl], ix.p[sl], ix.bs[sl], ix.ps[sl]
        drift(vb, lb, ib, d, qb)
        drift(vsb, lsb, ibs, d, qb)
        drift(vp, lp, ip, d, qp)
        drift(vsp, lsp, ips, d, qp)
        pb = mb[ib] + msb[ibs]
        pp = mp[ip] + msp[ips]
        Ab[sl], Ap[sl] = pb, pp
        vB = vb[ib] + vsb[ibs]
        vP = vp[ip] + vsp[ips]
        s, I = step(off[sl] + pb + pp, ix.y[sl])
        den = 1 + (vB + vP) * I
        for (m_, v_, idx, den_) in ((mb, vb, ib, den), (msb, vsb, ibs, den), (mp, vp, ip, den), (msp, vsp, ips, den)):
            u, inv = np.unique(idx, return_inverse=True)
            ds = np.zeros((len(u), nch))
            di = np.zeros((len(u), nch))
            np.add.at(ds, inv, s / den_)
            np.add.at(di, inv, I / den_)
            m_[u] += v_[u] * ds
            v_[u] = np.maximum(v_[u] - v_[u] ** 2 * di, 1e-6)
        e, rows = snap(mb, msb, vb, vsb, lb, lsb, qb, ib, d)
        recb.append((e, np.full(len(e), d), rows))
        e, rows = snap(mp, msp, vp, vsp, lp, lsp, qp, ip, d)
        recp.append((e, np.full(len(e), d), rows))
    return Ab, Ap, recb, recp


def pack(rec, path):
    ent = np.concatenate([r[0] for r in rec])
    day = np.concatenate([r[1] for r in rec])
    rows = np.vstack([r[2] for r in rec])
    o = np.lexsort((day, ent))
    np.savez(path, ent=ent[o].astype(np.int32), day=day[o].astype(np.int32), rows=rows[o])


def main():
    c = Ctx()
    hp = json.load(open(W3 / "hp.json"))
    X, pen, names = Y.design(c.pa, "physics_park", sc=c.sc)
    t = time.time()
    W0 = Y.fit_fe(X, c.lg, c.y, c.tr, pen, maxiter=50)
    log("W0", time.time() - t)
    off = c.lg + (X @ W0.astype(np.float32)).astype(np.float64)
    v0b, v0p, qb, qp = hp_arrays(c, hp, False)
    Ab, Ap, recb, recp = run_filter_snap(c.ix, off, v0b, v0p, qb, qp, hp["kappa"])
    log("filter done")
    A = Ab + Ap
    W1 = Y.fit_fe(X, c.lg + A, c.y, c.tr, pen, w0=W0, maxiter=60)
    log("W1", time.time() - t)
    eta = c.lg + A + (X @ W1.astype(np.float32)).astype(np.float64)
    P = Y.probs(eta).astype(np.float32)
    ref = np.load(W3 / "P_dyn_full.npy")
    mine = P[c.split != "train"]
    chk = {"max_abs_diff": float(np.abs(mine - ref).max()), "mean_abs_diff": float(np.abs(mine - ref).mean()), "n": int(len(ref))}
    log("check", chk)
    np.save(OUT4 / "W1.npy", W1)
    json.dump(names, open(OUT4 / "design_names.json", "w"))
    pack(recb, OUT4 / "states_b.npz")
    pack(recp, OUT4 / "states_p.npz")
    # entity code tables and league logits per day
    pd.Series(c.ix.bu).to_csv(OUT4 / "batter_ids.csv", index=False, header=["id"])
    pd.Series(c.ix.pu).to_csv(OUT4 / "pitcher_ids.csv", index=False, header=["id"])
    lgd = pd.DataFrame(c.lg).groupby(c.pa.day.to_numpy()).first()
    lgd.to_parquet(OUT4 / "lg_day.parquet")
    np.save(OUT4 / "v0.npy", np.vstack([v0b, v0p, qb, qp]))
    chk["hp"] = hp
    json.dump(chk, open(OUT4 / "check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
