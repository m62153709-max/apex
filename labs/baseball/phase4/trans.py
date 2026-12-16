"""Phase IV step 2: base-out transitions, pitch-count pmfs, starter and reliever exit hazards, all estimated on 2016-2021 only.
  uv run python -m apex.resources run --name mlb_p4_trans -- uv run python -m labs.baseball.phase4.trans
Output: data/processed/mlb_p4/parts.pkl and plays.parquet (cache)."""
import pickle

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from apex import PROCESSED
from labs.baseball.common import retro
from labs.baseball.phase2 import data as D
from labs.baseball.phase3 import corrected

OUT4 = PROCESSED / "mlb_p4"
COLS = ["gid", "inning", "top_bot", "vis_home", "batter", "pitcher", "batteam", "pitteam", "pa", "score_v", "score_h", "outs_pre",
        "outs_post", "br1_pre", "br2_pre", "br3_pre", "br1_post", "br2_post", "br3_post", "runs", "nump", "lp", "pn", "date",
        "gametype", "k", "walk", "single", "double", "triple", "hr", "bathand", "pithand", "site"]
RMAX = 5


def load_plays():
    f = OUT4 / "plays.parquet"
    if f.exists():
        return pd.read_parquet(f)
    bad = set(corrected.suspended().gid)
    fr = []
    for y in range(2015, 2027):
        d = retro(y, "plays", COLS)
        d = d[(d.gametype == "regular") & ~d.gid.isin(bad)].drop(columns="gametype")
        d["season"] = y
        fr.append(d)
    d = pd.concat(fr, ignore_index=True).sort_values(["date", "gid", "pn"]).reset_index(drop=True)
    d["day"] = D.to_day(d.date)
    d["cls"] = np.select([d.k == 1, d.walk == 1, d.single == 1, d.double == 1, d.triple == 1, d.hr == 1], [1, 2, 3, 4, 5, 6], 0)
    d["b_pre"] = d.br1_pre.notna() * 1 + d.br2_pre.notna() * 2 + d.br3_pre.notna() * 4
    d["b_post"] = d.br1_post.notna() * 1 + d.br2_post.notna() * 2 + d.br3_post.notna() * 4
    d["s_pre"] = d.outs_pre.astype(int) * 8 + d.b_pre
    d["s_post"] = np.where(d.outs_post >= 3, 24, np.minimum(d.outs_post.astype(int), 2) * 8 + d.b_post)
    d["nump"] = pd.to_numeric(d.nump, errors="coerce")
    d = d.drop(columns=[c for c in d.columns if c.startswith("br")])
    d.to_parquet(f)
    return d


def blocks(d):
    """One row per block = (non-PA rows) + the PA row that ends it; trailing blocks without a PA end the half-inning."""
    hk = d.gid.astype("category").cat.codes.to_numpy().astype(np.int64) * 1000 + d.inning.to_numpy() * 2 + d.top_bot.to_numpy()
    pa = d.pa.to_numpy()
    cs = np.cumsum(pa) - pa
    g = pd.DataFrame({"hk": hk, "pa": pa, "cs": cs})
    g["blk"] = g.groupby("hk").pa.cumsum() - g.pa   # PA rows close their own block
    g["i"] = np.arange(len(g))
    key = g.hk.to_numpy() * 100000 + g.blk.to_numpy()
    first = pd.Series(g.i.to_numpy()).groupby(key).first()
    last = pd.Series(g.i.to_numpy()).groupby(key).last()
    runs = pd.Series(d.runs.to_numpy()).groupby(key).sum()
    fi, la = first.to_numpy(), last.to_numpy()
    out = pd.DataFrame({"s0": d.s_pre.to_numpy()[fi], "s1": d.s_post.to_numpy()[la], "runs": runs.to_numpy(),
                        "has_pa": d.pa.to_numpy()[la] == 1, "cls": d.cls.to_numpy()[la], "season": d.season.to_numpy()[la],
                        "row_last": la})
    return out


def det_rule(c, s):
    """Fallback deterministic transition for (class, state) -> (state', runs)."""
    outs, b = divmod(s, 8)
    b1, b2, b3 = b & 1, (b >> 1) & 1, (b >> 2) & 1
    if c in (0, 1):
        o = outs + 1
        return (24 if o >= 3 else o * 8 + b), 0
    if c == 2:
        runs = 0
        if b1 and b2 and b3:
            runs = 1
        nb1, nb2, nb3 = 1, b2 or b1, b3 or (b1 and b2)
        return outs * 8 + nb1 + 2 * int(nb2) + 4 * int(nb3), runs
    if c == 3:
        return outs * 8 + 1 + 2 * b1, b2 + b3
    if c == 4:
        return outs * 8 + 2 + 4 * b1, b2 + b3 + 0
    if c == 5:
        return outs * 8 + 4, b1 + b2 + b3
    return outs * 8, b1 + b2 + b3 + 1


def fit_transitions(d, train_seasons=range(2016, 2022)):
    b = blocks(d)
    b = b[b.s0 < 24]
    b = b[b.season.isin(list(train_seasons))]
    T = np.zeros((7, 24, 25, RMAX + 1))
    pa = b[b.has_pa]
    np.add.at(T, (pa.cls.to_numpy(), pa.s0.to_numpy(), pa.s1.to_numpy(), np.minimum(pa.runs.to_numpy(), RMAX)), 1)
    it = b[~b.has_pa]
    I = np.zeros((24, RMAX + 1))
    np.add.at(I, (it.s0.to_numpy(), np.minimum(it.runs.to_numpy(), RMAX)), 1)
    nblk = T.sum((0, 2, 3)) + I.sum(1)
    h = I.sum(1) / np.maximum(nblk, 1)
    # conditional distributions
    P = np.zeros_like(T)
    fb = 0
    for c in range(7):
        for s in range(24):
            n = T[c, s].sum()
            if n >= 5:
                P[c, s] = T[c, s] / n
            else:
                s1, r = det_rule(c, s)
                P[c, s, s1, min(r, RMAX)] = 1.0
                fb += 1
    Ip = I / np.maximum(I.sum(1, keepdims=True), 1)
    Ip[I.sum(1) == 0, :] = 0
    Ip[I.sum(1) == 0, 0] = 1.0
    return {"P": P, "T_counts": T, "h_int": h, "I_runs": Ip, "n_fallback": fb, "n_blocks": int(len(b))}


def pitch_pmf(d, train_seasons=range(2016, 2022)):
    x = d[(d.pa == 1) & d.season.isin(list(train_seasons)) & (d.nump > 0)]
    pm = np.zeros((7, 16))
    np.add.at(pm, (x.cls.to_numpy(), np.minimum(x.nump.to_numpy().astype(int), 15)), 1)
    return pm / pm.sum(1, keepdims=True)


# ---------------------------------------------------------------------------------------------- hazards
def sp_features(pc, bf, ra, lead, start, outs, runners, inning, avg5, lgpc):
    pc1 = pc / 100.0
    inn = inning
    return np.column_stack([pc1, pc1 ** 2, bf >= 9, bf >= 18, bf >= 27, np.minimum(ra, 8) / 4.0, np.clip(lead, -6, 6) / 3.0,
                            start, outs == 1, outs == 2, runners, inn == 5, inn == 6, inn == 7, inn >= 8,
                            (avg5 - 90.0) / 15.0, (lgpc - 88.0) / 10.0, pc1 * start, np.minimum(ra, 8) / 4.0 * start,
                            np.clip(lead, -6, 6) / 3.0 * start]).astype(float)


def rp_features(pc, bf, ra, lead, start, outs, runners, inning):
    pc1 = pc / 100.0
    return np.column_stack([bf == 1, bf == 2, bf == 3, bf >= 4, pc1, pc1 ** 2, start, outs == 1, outs == 2, runners, inning == 7,
                            inning == 8, inning >= 9, np.clip(lead, -6, 6) / 3.0, np.minimum(ra, 4) / 2.0,
                            np.clip(lead, -6, 6) / 3.0 * (inning >= 8)]).astype(float)


def pa_frame(d):
    """PA rows with pitcher-sequence features (bf, pitch count, runs allowed by current pitcher, previous pitcher) per pitching team."""
    p = d[d.pa == 1].copy()
    p["pside"] = 1 - p.vis_home
    p["pit_key"] = p.gid + "|" + p.pside.astype(str)
    p["nump_f"] = p.nump.fillna(4.0)
    p = p.sort_values(["gid", "pn"]).reset_index(drop=True)
    grp = p.groupby("pit_key", sort=False)
    p["first_p"] = grp.pitcher.transform("first")
    p["is_sp"] = (p.pitcher == p.first_p).astype(int)
    gp = p.groupby(["pit_key", "pitcher"], sort=False)
    p["bf_before"] = gp.cumcount()
    p["pc_before"] = gp.nump_f.cumsum() - p.nump_f
    p["ra_before"] = gp.runs.cumsum() - p.runs
    p["lead"] = np.where(p.vis_home == 1, p.score_v - p.score_h, p.score_h - p.score_v)   # pitching team perspective, pre-PA
    hk = p.gid + "|" + p.inning.astype(str) + "|" + p.top_bot.astype(str)
    p["start_hi"] = (p.groupby(hk, sort=False).cumcount() == 0).astype(int)
    p["runners"] = ((p.s_pre % 8) > 0).astype(int)
    return p


def starts_table(p):
    st = p[p.is_sp == 1].groupby(["gid", "pitcher"]).agg(pc_total=("nump_f", "sum"), day=("day", "first"), season=("season", "first")).reset_index()
    st = st.sort_values(["pitcher", "day"]).reset_index(drop=True)
    st["avg5"] = st.groupby("pitcher").pc_total.transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    return st


def league_pc(st):
    """trailing 365-day mean SP pitch count by day (strictly earlier days)."""
    mx = int(st.day.max()) + 2
    s = np.zeros(mx)
    n = np.zeros(mx)
    np.add.at(s, st.day.to_numpy(), st.pc_total.to_numpy())
    np.add.at(n, st.day.to_numpy(), 1)
    cs, cn = np.concatenate([[0], np.cumsum(s)]), np.concatenate([[0], np.cumsum(n)])
    d = np.arange(mx)
    lo = np.maximum(d - 365, 0)
    w = (cs[d] - cs[lo]) / np.maximum(cn[d] - cn[lo], 1)
    w[cn[d] - cn[lo] < 50] = 88.0
    return w


def fit_hazards(d, train_seasons=range(2016, 2022)):
    p = pa_frame(d)
    st = starts_table(p)
    lgpc = league_pc(st)
    avg5 = st.set_index(["gid", "pitcher"]).avg5
    # evaluation points: consecutive PAs of the same pitching team; features describe the previous pitcher after his last PA
    p["prev_pit"] = p.groupby("pit_key", sort=False).pitcher.shift(1)
    for c in ("bf_before", "pc_before", "ra_before", "nump_f", "runs", "is_sp"):
        p["prev_" + c] = p.groupby("pit_key", sort=False)[c].shift(1)
    e = p[p.prev_pit.notna() & p.season.isin(list(train_seasons))].copy()
    e["bf"] = e.prev_bf_before + 1
    e["pc"] = e.prev_pc_before + e.prev_nump_f
    e["ra"] = e.prev_ra_before + e.prev_runs
    e["exit"] = (e.pitcher != e.prev_pit).astype(int)
    sp = e[e.prev_is_sp == 1].copy()
    a5 = avg5.reindex(pd.MultiIndex.from_arrays([sp.gid, sp.prev_pit])).to_numpy()
    sp["a5"] = np.where(np.isfinite(a5), a5, 88.0)
    Xs = sp_features(sp.pc.to_numpy(), sp.bf.to_numpy(), sp.ra.to_numpy(), sp.lead.to_numpy(), sp.start_hi.to_numpy(), sp.outs_pre.to_numpy(),
                     sp.runners.to_numpy(), sp.inning.to_numpy(), sp.a5.to_numpy(), lgpc[sp.day.to_numpy()])
    ms = LogisticRegression(C=10.0, max_iter=2000).fit(Xs, sp["exit"])
    rp = e[e.prev_is_sp == 0]
    Xr = rp_features(rp.pc.to_numpy(), rp.bf.to_numpy(), rp.ra.to_numpy(), rp.lead.to_numpy(), rp.start_hi.to_numpy(), rp.outs_pre.to_numpy(),
                     rp.runners.to_numpy(), rp.inning.to_numpy())
    mr = LogisticRegression(C=10.0, max_iter=2000).fit(Xr, rp["exit"])
    info = {"sp_n": int(len(sp)), "sp_exit_rate": float(sp["exit"].mean()), "rp_n": int(len(rp)), "rp_exit_rate": float(rp["exit"].mean()),
            "sp_in_sample_logloss": float(-np.mean(np.log(np.where(sp["exit"] == 1, ms.predict_proba(Xs)[:, 1], ms.predict_proba(Xs)[:, 0])))),
            "rp_in_sample_logloss": float(-np.mean(np.log(np.where(rp["exit"] == 1, mr.predict_proba(Xr)[:, 1], mr.predict_proba(Xr)[:, 0]))))}
    return {"sp": ms, "rp": mr, "info": info, "lgpc": lgpc}, st


def main():
    d = load_plays()
    print("plays", len(d), flush=True)
    tr = fit_transitions(d)
    print("transitions: blocks", tr["n_blocks"], "fallback cells", tr["n_fallback"], "interrupt mean", float(tr["h_int"].mean()), flush=True)
    pp = pitch_pmf(d)
    hz, st = fit_hazards(d)
    print(hz["info"], flush=True)
    pickle.dump({"trans": tr, "pitch_pmf": pp, "haz": hz}, open(OUT4 / "parts.pkl", "wb"))
    st.to_parquet(OUT4 / "starts_pc.parquet")


if __name__ == "__main__":
    main()
