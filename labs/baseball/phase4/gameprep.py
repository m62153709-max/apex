"""Phase IV step 3: per-game tables for the simulator (pre-game information only).
For every game: lineup (actual / projected), starter (actual / rotation candidates), bullpen composites, and the additive eta
contributions Ctab[game, batting side, slot, pitcher role, class] (+ standard-deviation tables for ability-uncertainty draws).
Pitcher roles: 0 actual starter, 1..5 rotation candidates, 6 right-handed bullpen composite, 7 left-handed bullpen composite.
"""
import json
import pickle

import numpy as np
import pandas as pd

from apex import PROCESSED
from labs.baseball.phase2 import data as D
from labs.baseball.phase3 import dynpa as Y

OUT4 = PROCESSED / "mlb_p4"
OUT3 = PROCESSED / "mlb_p3"
NR = 8


class Store:
    """Posterior-state snapshots: as-of lookup strictly before a day."""

    def __init__(self):
        self.W = np.load(OUT4 / "W1.npy")
        self.names = json.load(open(OUT4 / "design_names.json"))
        self.ix = {n: i for i, n in enumerate(self.names)}
        v0 = np.load(OUT4 / "v0.npy")
        self.v0b, self.v0p, self.qb, self.qp = v0
        self.kappa = json.load(open(PROCESSED / "mlb_p3" / "e25" / "hp.json"))["kappa"]
        self.st = {}
        self.code = {}
        for k, f, idf in (("b", "states_b.npz", "batter_ids.csv"), ("p", "states_p.npz", "pitcher_ids.csv")):
            z = np.load(OUT4 / f)
            ids = pd.read_csv(OUT4 / idf).id.astype(str)
            self.code[k] = pd.Index(ids)
            self.st[k] = (z["ent"].astype(np.int64) * 100000 + z["day"], z["ent"], z["day"], z["rows"])

    def get(self, kind, ids, day):
        keys, ent, dd, rows = self.st[kind]
        code = self.code[kind].get_indexer(np.asarray(ids, dtype=object))
        day = np.broadcast_to(np.asarray(day), code.shape)
        pos = np.searchsorted(keys, code.astype(np.int64) * 100000 + day, side="left") - 1
        ok = (code >= 0) & (pos >= 0)
        posc = np.maximum(pos, 0)
        ok &= ent[posc] == code
        v0 = self.v0b if kind == "b" else self.v0p
        q = self.qb if kind == "b" else self.qp
        dflt = np.concatenate([np.zeros(18), v0, self.kappa * v0, self.kappa * v0])
        out = np.where(ok[:, None], rows[posc].astype(np.float64), dflt[None, :])
        gap = np.where(ok, day - dd[posc], 0)[:, None]
        out[:, 18:] += np.tile(q, 3)[None, :] * gap
        return out


def last_row_index(ent_codes, days, q_codes, q_days):
    """index into the PA table of the last row (day <= q_day) of each queried entity; -1 when none."""
    o = np.lexsort((days, ent_codes))
    keys = ent_codes[o].astype(np.int64) * 100000 + days[o]
    pos = np.searchsorted(keys, q_codes.astype(np.int64) * 100000 + q_days, side="right") - 1
    ok = (pos >= 0) & (q_codes >= 0)
    posc = np.maximum(pos, 0)
    ok &= (keys[posc] // 100000) == q_codes
    return np.where(ok, o[posc], -1)


class Prep:
    def __init__(self):
        self.S = Store()
        self.pa = Y.prep()
        self.sc = np.load(OUT3 / "e25" / "sc.npy")
        self.players = D.players()
        pa = self.pa
        self.bcode = pd.Index(pa.batter.unique())
        self.pcode = pd.Index(pa.pitcher.unique())
        self.bc = self.bcode.get_indexer(pa.batter)
        self.pc_ = self.pcode.get_indexer(pa.pitcher)
        self.day = pa.day.to_numpy()
        lg = pd.read_parquet(OUT4 / "lg_day.parquet")
        self.lgday = lg.reindex(np.arange(int(self.day.max()) + 2)).ffill().to_numpy()
        self.parts = pickle.load(open(OUT4 / "parts.pkl", "rb"))
        self.W = self.S.W
        self.ix = self.S.ix
        self.starts = pd.read_parquet(OUT4 / "starts_pc.parquet")
        self.gl = None

    # ------------------------------------------------------------------ game lineups
    def lineups(self):
        pa = self.pa
        d = pa[["gid", "home", "batter", "pitcher", "batteam", "pitteam", "day", "season"]].copy()
        d["i"] = np.arange(len(d))
        first9 = d.groupby(["gid", "home"], sort=False).head(9)
        L = first9.groupby(["gid", "home"], sort=False).batter.apply(list)
        nd = first9.groupby(["gid", "home"], sort=False).batter.nunique()
        sp = d.groupby(["gid", "home"], sort=False).pitcher.first()   # pitcher faced by team `home`'s batters = other side's starter
        team = d.groupby(["gid", "home"], sort=False).batteam.first()
        meta = d.groupby("gid", sort=False)[["day", "season"]].first()
        rows = []
        for gid in meta.index:
            try:
                la, lh = L[(gid, 0)], L[(gid, 1)]
            except KeyError:
                continue
            if len(la) < 9 or len(lh) < 9 or nd[(gid, 0)] < 9 or nd[(gid, 1)] < 9:
                continue
            rows.append({"gid": gid, "day": int(meta.day[gid]), "season": int(meta.season[gid]),
                         "team0": team[(gid, 0)], "team1": team[(gid, 1)], "lu0": la, "lu1": lh,
                         "sp0": sp[(gid, 1)], "sp1": sp[(gid, 0)]})   # sp_s = starter of side s (pitches to the other side)
        g = pd.DataFrame(rows).reset_index(drop=True)
        g["g"] = np.arange(len(g))
        self.gl = g
        return g

    # ------------------------------------------------------------------ per-entity feature rows
    def batter_feats(self, ids, day):
        q = self.bcode.get_indexer(np.asarray(ids, dtype=object))
        r = last_row_index(self.bc, self.day, q, np.broadcast_to(day, q.shape))
        ok = r >= 0
        rr = np.maximum(r, 0)
        age = np.where(ok, self.pa.bage.to_numpy()[rr], 28.0)
        sc = np.where(ok[:, None], self.sc[rr, :8], 0.0)
        pb = np.where(ok, self.pa.pit_bat.to_numpy()[rr], 0)
        return age, sc, pb

    def pitcher_feats(self, ids, day):
        q = self.pcode.get_indexer(np.asarray(ids, dtype=object))
        r = last_row_index(self.pc_, self.day, q, np.broadcast_to(day, q.shape))
        ok = r >= 0
        rr = np.maximum(r, 0)
        age = np.where(ok, self.pa.page.to_numpy()[rr], 28.0)
        sc = np.where(ok[:, None], self.sc[rr, 8:], 0.0)
        return age, sc

    def codes(self, ids):
        bat = self.players.bat.reindex(ids).to_numpy()
        thr = self.players.throw.reindex(ids).to_numpy()
        return bat, thr

    def Wc(self, name):
        return self.W[self.ix[name]]

    def batter_table(self, ids, day, bs_home):
        """ids (n,), day (n,), bs_home (n,) -> Btab (n,2,6), sd (n,2,6), jtab (n,2) for pitcher hand h=0 (R), 1 (L)."""
        n = len(ids)
        row = self.S.get("b", ids, day)
        age, sc, pb = self.batter_feats(ids, day)
        bat, _ = self.codes(ids)
        a = (age - 28.0) / 5.0
        feb = (a[:, None] * self.Wc("bage")[None] + a[:, None] ** 2 * self.Wc("bage2")[None]
               + sc @ np.vstack([self.Wc(f"sc{k}") for k in range(8)]) + pb[:, None] * self.Wc("pit_bat")[None]
               + bs_home[:, None] * self.Wc("home")[None] + self.Wc("const")[None])
        Bt, sd, jt = np.zeros((n, 2, 6)), np.zeros((n, 2, 6)), np.zeros((n, 2), dtype=np.int8)
        for h in (0, 1):
            j = (bat == "L").astype(int)   # 1 = bats left; switch hitters are "R" in the frozen PA model (raw bathand "B" is mapped to R)
            fe = (feb + j[:, None] * self.Wc("bat_L")[None] + (j == h)[:, None] * self.Wc("same_hand")[None]
                  + h * self.Wc("pit_L")[None] + ((j == 1) & (h == 1))[:, None] * self.Wc("same_L")[None])
            Bt[:, h] = row[:, 0:6] + row[:, 6 + 6 * h:12 + 6 * h] + fe
            sd[:, h] = np.sqrt(np.maximum(row[:, 18:24] + row[:, 24 + 6 * h:30 + 6 * h], 0))
            jt[:, h] = j
        return Bt, sd, jt

    def pitcher_table(self, ids, day):
        """-> Ptab (n,2,6) indexed by batter side j (0 R, 1 L), sd (n,2,6), hand h (n,)."""
        row = self.S.get("p", ids, day)
        age, sc = self.pitcher_feats(ids, day)
        _, thr = self.codes(ids)
        a = (age - 28.0) / 5.0
        fe = (a[:, None] * self.Wc("page")[None] + a[:, None] ** 2 * self.Wc("page2")[None]
              + sc @ np.vstack([self.Wc(f"sc{k}") for k in range(8, 17)]))
        Pt, sd = np.zeros((len(ids), 2, 6)), np.zeros((len(ids), 2, 6))
        for j in (0, 1):
            Pt[:, j] = row[:, 0:6] + row[:, 6 + 6 * j:12 + 6 * j] + fe
            sd[:, j] = np.sqrt(np.maximum(row[:, 18:24] + row[:, 24 + 6 * j:30 + 6 * j], 0))
        return Pt, sd, (thr == "L").astype(np.int8)

    # ------------------------------------------------------------------ bullpen composite
    def bullpen_cumulative(self):
        pa = self.pa
        rel = np.flatnonzero(pa.is_sp.to_numpy() == 0)
        r = pa.iloc[rel]
        row = self.S.get("p", r.pitcher.to_numpy(), r.day.to_numpy())
        j = (r.bathand == "L").to_numpy().astype(int)
        h = (r.pithand == "L").to_numpy().astype(int)
        age = (r.page.to_numpy() - 28.0) / 5.0
        fe = (age[:, None] * self.Wc("page")[None] + age[:, None] ** 2 * self.Wc("page2")[None]
              + self.sc[rel, 8:] @ np.vstack([self.Wc(f"sc{k}") for k in range(8, 17)]))
        val = row[:, 0:6] + np.where(j[:, None] == 1, row[:, 12:18], row[:, 6:12]) + fe
        teams = pd.Index(sorted(pa.pitteam.unique()))
        self.teams = teams
        tc = teams.get_indexer(r.pitteam)
        k = tc * 4 + h * 2 + j
        nd = int(self.day.max()) + 2
        K = len(teams) * 4
        S = np.zeros((K, nd + 1, 7))
        dd = r.day.to_numpy()
        np.add.at(S, (k, dd + 1), np.hstack([val, np.ones((len(val), 1))]))
        self.Cb = np.cumsum(S, axis=1)   # Cb[k, d] = sum over days < d
        # league all-teams window cache computed on demand
        self.Cb_lg = self.Cb.reshape(len(teams), 4, nd + 1, 7).sum(0)

    def bullpen(self, team, day):
        """composite Ptab (n,2(hand),2(j),6) and P(L) for relievers: 30-day window, shrunk to league (prior 40 PA)."""
        tc = self.teams.get_indexer(team)
        lo = np.maximum(day - 30, 0)
        out = np.zeros((len(team), 2, 2, 6))
        cnt = np.zeros((len(team), 2))
        for h in (0, 1):
            for j in (0, 1):
                k = tc * 4 + h * 2 + j
                s = self.Cb[k, day] - self.Cb[k, lo]
                kk = h * 2 + j
                sl = self.Cb_lg[kk, day] - self.Cb_lg[kk, lo]
                prior = sl[:, :6] / np.maximum(sl[:, 6:7], 1)
                out[:, h, j] = (s[:, :6] + 40 * prior) / (s[:, 6:7] + 40)
                cnt[:, h] += s[:, 6]
        lgl = self.Cb_lg[2:4, :].sum(0)
        lgn = self.Cb_lg.sum(0)
        pl_lg = (lgl[day, 6] - lgl[lo, 6]) / np.maximum(lgn[day, 6] - lgn[lo, 6], 1)
        pL = (cnt[:, 1] + 40 * pl_lg) / (cnt.sum(1) + 40)
        return out, pL

    # ------------------------------------------------------------------ rotation, projected lineup, avg5
    def _team_index(self):
        g = self.gl
        self.hist = {}
        for s in (0, 1):
            for t, d in g.groupby(f"team{s}"):
                rows = d[["day", f"lu{s}", f"sp{s}"]].values.tolist()
                self.hist.setdefault(t, []).extend(rows)
        for t in self.hist:
            self.hist[t].sort(key=lambda r: r[0])
            self.hist[t] = (np.array([r[0] for r in self.hist[t]]), [r[1] for r in self.hist[t]], [r[2] for r in self.hist[t]])
        st = self.starts.sort_values(["pitcher", "day"])
        st["a5"] = st.groupby("pitcher").pc_total.transform(lambda x: x.rolling(5, min_periods=1).mean())
        self.st_by = {p: (d.day.to_numpy(), d.a5.to_numpy()) for p, d in st.groupby("pitcher")}

    def avg5(self, p, day):
        v = self.st_by.get(p)
        if v is None:
            return 88.0
        pos = np.searchsorted(v[0], day, side="left") - 1
        return float(v[1][pos]) if pos >= 0 else 88.0

    def rotation(self, team, day, k=5):
        days, lus, sps = self.hist[team]
        pos = np.searchsorted(days, day, side="left")
        out = []
        for i in range(pos - 1, -1, -1):
            if sps[i] not in out:
                out.append(sps[i])
            if len(out) == k:
                break
        return out

    def projected_lineup(self, team, day):
        days, lus, sps = self.hist[team]
        hi = np.searchsorted(days, day, side="left")
        lo = np.searchsorted(days, day - 14, side="left")
        if hi - lo < 3:
            lo = max(0, hi - 8)
        cnt, slot, last = {}, {}, {}
        for i in range(lo, hi):
            for s_, b in enumerate(lus[i]):
                cnt[b] = cnt.get(b, 0) + 1
                slot.setdefault(b, []).append(s_)
                last[b] = i
        order = sorted(cnt, key=lambda b: (-cnt[b], -last[b]))[:9]
        order = sorted(order, key=lambda b: np.mean(slot[b]))
        pad = 9 - len(order)
        return order + [""] * pad, pad

    # ------------------------------------------------------------------ build tables for a game list
    def build(self, gids):
        g = self.gl.set_index("gid").loc[gids].reset_index()
        G = len(g)
        W = self.W
        day = g.day.to_numpy()
        res = {"gid": np.array(g.gid), "day": day, "season": g.season.to_numpy(), "lg0": self.lgday[day]}
        # environment per game from the first PA row
        pa = self.pa
        fr = pa.groupby("gid", sort=False).head(1).set_index("gid").loc[gids]
        carry = Y.carry_index(fr) / 10.0
        site = np.array([W[self.ix[f"site_{s}"]] if f"site_{s}" in self.ix else np.zeros(6) for s in fr.site])
        res["carry"] = carry
        env = site + carry[:, None] * self.Wc("carry")[None]
        envL = carry[:, None] * self.Wc("carry_hand")[None]
        # pitcher side tables (shared by lineup versions); defending side ds pitches to batting side 1-ds
        Pt = np.zeros((G, 2, NR, 2, 6))
        sdP = np.zeros((G, 2, NR, 2, 6))
        hand = np.zeros((G, 2, NR), dtype=np.int8)
        avg5 = np.full((G, 2, 6), 88.0)
        ncand = np.zeros((G, 2), dtype=np.int8)
        pL = np.zeros((G, 2))
        rot_ids = {}
        for ds in (0, 1):
            team = g[f"team{ds}"].to_numpy()
            pen, pl = self.bullpen(team, day)
            pL[:, ds] = pl
            actual = g[f"sp{ds}"].to_numpy()
            cands = [self.rotation(t, d) for t, d in zip(team, day)]
            ncand[:, ds] = [len(c) for c in cands]
            ids = [actual] + [np.array([c[k] if len(c) > k else "" for c in cands], dtype=object) for k in range(5)]
            for r, ii in enumerate(ids):
                a, s_, hh = self.pitcher_table(ii, day)
                Pt[:, ds, r], sdP[:, ds, r], hand[:, ds, r] = a, s_, hh
                avg5[:, ds, r] = [self.avg5(p, d) if p else 88.0 for p, d in zip(ii, day)]
            for r, h in ((6, 0), (7, 1)):
                Pt[:, ds, r] = pen[:, h]
                hand[:, ds, r] = h
            rot_ids[ds] = ids
        res.update(ncand=ncand, pL=pL, avg5=avg5, hand=hand)
        res["sp_ids"] = np.array([rot_ids[ds][0] for ds in (0, 1)], dtype=object).T
        # lineup versions
        for ver in ("act", "proj"):
            C = np.zeros((G, 2, 9, NR, 6), dtype=np.float32)
            sB = np.zeros((G, 2, 9, NR, 6), dtype=np.float32)
            sP = np.zeros((G, 2, 9, NR, 6), dtype=np.float32)
            pads = np.zeros((G, 2), dtype=np.int8)
            for bs in (0, 1):
                ds = 1 - bs
                if ver == "act":
                    lu = np.array([x for x in g[f"lu{bs}"]], dtype=object)
                else:
                    pr = [self.projected_lineup(t, d) for t, d in zip(g[f"team{bs}"], day)]
                    lu = np.array([p[0] for p in pr], dtype=object)
                    pads[:, bs] = [p[1] for p in pr]
                flat = lu.reshape(-1)
                dflat = np.repeat(day, 9)
                Bt, sdb, jt = self.batter_table(flat, dflat, np.full(len(flat), bs))
                Bt, sdb, jt = Bt.reshape(G, 9, 2, 6), sdb.reshape(G, 9, 2, 6), jt.reshape(G, 9, 2)
                for r in range(NR):
                    h = hand[:, ds, r]
                    gi = np.arange(G)[:, None]
                    sl = np.arange(9)[None, :]
                    hh = h[:, None]
                    j = jt[gi, sl, hh]                                   # (G,9)
                    c = Bt[gi, sl, hh] + Pt[gi[:, 0], ds, r][np.arange(G)[:, None], j] + env[:, None, :] + (j[:, :, None] == 1) * envL[:, None, :]
                    if r <= 5:
                        c = c + self.Wc("is_sp")[None, None]
                    C[:, bs, :, r] = c
                    sB[:, bs, :, r] = sdb[gi, sl, hh]
                    sP[:, bs, :, r] = sdP[gi[:, 0], ds, r][np.arange(G)[:, None], j]
            res[f"C_{ver}"], res[f"sB_{ver}"], res[f"sP_{ver}"], res[f"pad_{ver}"] = C, sB, sP, pads
        return res


def make(gids, name):
    P = Prep()
    P.lineups()
    P._team_index()
    P.bullpen_cumulative()
    gl = P.gl
    have = set(gl.gid)
    gids = [x for x in gids if x in have]
    out = P.build(np.array(gids))
    np.savez_compressed(OUT4 / f"games_{name}.npz", **{k: v for k, v in out.items()})
    return out, P
