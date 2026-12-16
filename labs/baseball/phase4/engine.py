"""Phase IV step 4: vectorised plate-appearance / half-inning / game Monte Carlo engine.
All sims of a chunk of games advance one PA per step.  See research/reports/mlb_tennis_phase4_prereg.md section 1."""
import json
import pickle

import numpy as np

from apex import PROCESSED

OUT4 = PROCESSED / "mlb_p4"
RM = 6


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


class Engine:
    def __init__(self):
        parts = pickle.load(open(OUT4 / "parts.pkl", "rb"))
        T = parts["trans"]
        P = T["P"].reshape(7 * 24, 25 * RM)
        cdf = np.cumsum(P, 1)
        cdf = cdf / cdf[:, -1:]
        cdf[:, -1] = 1.0
        self.tk = (np.arange(7 * 24)[:, None] * 2 + cdf).ravel()
        self.h_int = T["h_int"]
        self.I_cdf = np.cumsum(T["I_runs"], 1)
        self.I_cdf[:, -1] = 1.0
        self.pp_cdf = np.cumsum(parts["pitch_pmf"], 1)
        self.pp_cdf[:, -1] = 1.0
        hz = parts["haz"]
        self.sp_c, self.sp_b = hz["sp"].coef_[0], hz["sp"].intercept_[0]
        self.rp_c, self.rp_b = hz["rp"].coef_[0], hz["rp"].intercept_[0]
        self.lgpc = hz["lgpc"]
        W = np.load(OUT4 / "W1.npy")
        names = json.load(open(OUT4 / "design_names.json"))
        ix = {n: i for i, n in enumerate(names)}
        self.W = {k: W[ix[k]] for k in ("tto2", "tto3", "pc", "pc2", "pc_sp")}

    # ------------------------------------------------------------------------------------------------ hazards
    def sp_exit_p(self, pc, bf, ra, lead, start, outs, runners, inning, avg5, lgpc):
        from labs.baseball.phase4.trans import sp_features
        X = sp_features(pc, bf, ra, lead, start, outs, runners, inning, avg5, lgpc)
        return _sigmoid(X @ self.sp_c + self.sp_b)

    def rp_exit_p(self, pc, bf, ra, lead, start, outs, runners, inning):
        from labs.baseball.phase4.trans import rp_features
        X = rp_features(pc, bf, ra, lead, start, outs, runners, inning)
        return _sigmoid(X @ self.rp_c + self.rp_b)

    # ------------------------------------------------------------------------------------------------ simulate
    def simulate(self, tab, ver, sp_known, N, seed, u_scale=0.0, sig_g=0.0, chunk_sims=120000, ghost=True):
        C, sB, sP = tab[f"C_{ver}"], tab[f"sB_{ver}"], tab[f"sP_{ver}"]
        G = C.shape[0]
        Gc = max(1, chunk_sims // N)
        res = {"joint": np.zeros((G, 20, 20), np.int32), "extra": np.zeros(G), "rb": np.zeros((G, 12, 2, RM), np.int32),
               "played": np.zeros((G, 12, 2), np.int32), "npa": np.zeros(G), "home_win": np.zeros(G)}
        for c0 in range(0, G, Gc):
            sl = slice(c0, min(G, c0 + Gc))
            out = self._chunk(C[sl], sB[sl], sP[sl], tab["lg0"][sl], tab["pL"][sl], tab["avg5"][sl], tab["ncand"][sl], tab["day"][sl],
                              sp_known, N, np.random.default_rng([seed, c0]), u_scale, sig_g, ghost)
            for k in res:
                res[k][sl] = out[k]
        return res

    def _chunk(self, C, sB, sP, lg0, pL, avg5, ncand, day, sp_known, N, rng, u_scale, sig_g, ghost):
        Gc = C.shape[0]
        S = Gc * N
        gl = np.repeat(np.arange(Gc), N)
        Cf = C.reshape(Gc, 2, 9, 8, 6)
        inn = np.ones(S, np.int8)
        half = np.zeros(S, np.int8)
        outs = np.zeros(S, np.int8)
        bases = np.zeros(S, np.int8)
        score = np.zeros((S, 2), np.int16)
        slot = np.zeros((S, 2), np.int8)
        bf = np.zeros((S, 2), np.int16)
        pcnt = np.zeros((S, 2), np.float32)
        ra = np.zeros((S, 2), np.int16)
        is_sp = np.ones((S, 2), bool)
        pa_in = np.zeros(S, np.int16)
        done = np.zeros(S, bool)
        rb = np.zeros((S, 12, 2), np.int8)
        played = np.zeros((S, 12, 2), bool)
        npa = np.zeros(S, np.int16)
        role = np.zeros((S, 2), np.int8)
        if not sp_known:
            nc = np.maximum(ncand[gl], 1)
            role[:] = 1 + (rng.random((S, 2)) * nc).astype(np.int8)
            role[ncand[gl] == 0] = 0
        shock = (rng.normal(0, sig_g, S) if sig_g > 0 else None)
        if u_scale > 0:
            zb = (rng.standard_normal((S, 2, 9, 6), dtype=np.float32) * u_scale)
            zp = (rng.standard_normal((S, 2, 8, 6), dtype=np.float32) * u_scale)
        W = self.W
        lgpc_g = self.lgpc[np.minimum(day, len(self.lgpc) - 1)]
        active = np.arange(S)
        while active.size:
            a = active
            h = half[a].astype(np.int64)
            ds = 1 - h
            g = gl[a]
            # ---- pitching change before the PA
            bfa = bf[a, ds]
            cand = bfa >= 1
            if cand.any():
                ci = np.flatnonzero(cand)
                aa, dd_, gg = a[ci], ds[ci], g[ci]
                lead = (score[aa, dd_] - score[aa, 1 - dd_]).astype(float)
                start = (pa_in[aa] == 0).astype(float)
                outs_ = outs[aa]
                runners = (bases[aa] > 0).astype(float)
                inning = inn[aa]
                spm = is_sp[aa, dd_]
                p = np.zeros(len(ci))
                if spm.any():
                    k = np.flatnonzero(spm)
                    a5 = avg5[gg[k], dd_[k], role[aa[k], dd_[k]].clip(0, 5)]
                    p[k] = self.sp_exit_p(pcnt[aa[k], dd_[k]].astype(float), bf[aa[k], dd_[k]], ra[aa[k], dd_[k]], lead[k], start[k],
                                          outs_[k], runners[k], inning[k], a5, lgpc_g[gg[k]])
                if (~spm).any():
                    k = np.flatnonzero(~spm)
                    p[k] = self.rp_exit_p(pcnt[aa[k], dd_[k]].astype(float), bf[aa[k], dd_[k]], ra[aa[k], dd_[k]], lead[k], start[k],
                                          outs_[k], runners[k], inning[k])
                ex = rng.random(len(ci)) < p
                if ex.any():
                    e = np.flatnonzero(ex)
                    ae, de, ge = aa[e], dd_[e], gg[e]
                    role[ae, de] = 6 + (rng.random(len(e)) < pL[ge, de]).astype(np.int8)
                    is_sp[ae, de] = False
                    bf[ae, de] = 0
                    pcnt[ae, de] = 0
                    ra[ae, de] = 0
            # ---- PA outcome
            sl_ = slot[a, h].astype(np.int64)
            rl = role[a, ds].astype(np.int64)
            eta = lg0[g] + Cf[g, h, sl_, rl].astype(np.float64)
            spn = is_sp[a, ds]
            bfx = bf[a, ds]
            tto = np.minimum(bfx // 9 + 1, 4)
            pc1 = pcnt[a, ds] / 100.0
            eta += (spn & (tto == 2))[:, None] * W["tto2"][None] + (spn & (tto >= 3))[:, None] * W["tto3"][None]
            eta += pc1[:, None] * W["pc"][None] + (pc1 ** 2)[:, None] * W["pc2"][None] + (spn * pc1)[:, None] * W["pc_sp"][None]
            if shock is not None:
                eta += shock[a][:, None]
            if u_scale > 0:
                eta += sB[g, h, sl_, rl] * zb[a, h, sl_] + sP[g, h, sl_, rl] * zp[a, ds, rl]
            ex_ = np.exp(eta)
            den = 1.0 + ex_.sum(1)
            cum = np.cumsum(np.hstack([1.0 / den[:, None], ex_ / den[:, None]]), 1)
            u = rng.random(len(a))
            cls = (u[:, None] > cum[:, :6]).sum(1)
            # pitch count
            npit = (rng.random(len(a))[:, None] > self.pp_cdf[cls]).sum(1)
            pcnt[a, ds] += np.maximum(npit, 1)
            bf[a, ds] += 1
            # ---- base-out transition
            s = outs[a].astype(np.int64) * 8 + bases[a]
            inter = rng.random(len(a)) < self.h_int[s]
            row = cls * 24 + s
            pos = np.searchsorted(self.tk, row * 2 + rng.random(len(a)), side="right") - row * 150
            pos = np.minimum(pos, 149)
            s2 = pos // RM
            r = (pos % RM).astype(np.int64)
            if inter.any():
                k = np.flatnonzero(inter)
                s2[k] = 24
                r[k] = (rng.random(len(k))[:, None] > self.I_cdf[s[k]]).sum(1)
            # walk-off cap
            hs, aw = score[a, 1].astype(np.int64), score[a, 0].astype(np.int64)
            cond = (h == 1) & (inn[a] >= 9)
            need = aw - hs + 1
            r = np.where(cond & (r > need) & (cls != 6) & (need > 0), need, r)
            score[a, h] += r.astype(np.int16)
            ra[a, ds] += r.astype(np.int16)
            ii = np.minimum(inn[a].astype(np.int64), 12) - 1
            rb[a, ii, h] += r.astype(np.int8)
            played[a, ii, h] = True
            npa[a] += 1
            pa_in[a] += 1
            slot[a, h] = (slot[a, h] + 1) % 9
            wo = cond & (score[a, 1] > score[a, 0])
            ended = (s2 == 24) & ~wo
            keep = ~ended
            ok = np.flatnonzero(keep)
            outs[a[ok]] = (s2[ok] // 8).astype(np.int8)
            bases[a[ok]] = (s2[ok] % 8).astype(np.int8)
            done[a[wo]] = True
            if ended.any():
                e = np.flatnonzero(ended)
                ae, he = a[e], h[e]
                ie = inn[ae]
                top = he == 0
                homelead = score[ae, 1] > score[ae, 0]
                tied = score[ae, 1] == score[ae, 0]
                fin = (top & (ie >= 9) & homelead) | (~top & (ie >= 9) & ~tied) | (ie >= 25)
                done[ae[fin]] = True
                nxt = ae[~fin]
                ht = top[~fin]
                inn[nxt[~ht]] += 1
                half[nxt] = np.where(ht, 1, 0).astype(np.int8)
                outs[ae] = 0
                bases[ae] = 0
                pa_in[ae] = 0
                if ghost:
                    gi = nxt[inn[nxt] >= 10]
                    bases[gi] = 2
            active = a[~done[a]]
        sc = score.astype(np.int64).reshape(Gc, N, 2)
        out = {}
        a_ = np.minimum(sc[:, :, 0], 19)
        h_ = np.minimum(sc[:, :, 1], 19)
        idx = (np.arange(Gc)[:, None] * 400 + a_ * 20 + h_).ravel()
        out["joint"] = np.bincount(idx, minlength=Gc * 400).reshape(Gc, 20, 20)
        out["extra"] = (inn.reshape(Gc, N) > 9).mean(1)
        out["npa"] = npa.reshape(Gc, N).mean(1)
        out["home_win"] = ((sc[:, :, 1] > sc[:, :, 0]) + 0.5 * (sc[:, :, 1] == sc[:, :, 0])).mean(1)
        rbm = np.zeros((Gc, 12, 2, RM), np.int64)
        pl = played.reshape(Gc, N, 12, 2)
        rr = np.minimum(rb.reshape(Gc, N, 12, 2), RM - 1).astype(np.int64)
        for i in range(12):
            for hh in (0, 1):
                m = pl[:, :, i, hh]
                cnt = np.zeros((Gc, RM))
                for k in range(RM):
                    cnt[:, k] = ((rr[:, :, i, hh] == k) & m).sum(1)
                rbm[:, i, hh] = cnt
        out["rb"] = rbm
        out["played"] = pl.sum(1)
        return out
