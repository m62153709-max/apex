"""Audit of NFL-E53: (1) own rescoring of the saved pmfs, (2) fairer comparators fitted ONLY on 2008-2017 (scale-tuned Gaussian,
smoothed key-number reweight, rank-1 reweight x scale), (3) leakage check: re-run the QB-less filter with frozen theta after scrambling
all scores from 2003 on and compare 1999-2002 predictions.  No use of 2003-05 outcomes in any fit.
uv run python -m apex.resources run --name audit-nfl4 -- uv run python -m labs.audit.phase4.keynum_audit"""
import json, copy
import numpy as np, pandas as pd
from apex import ROOT
from labs.football.phase3.team import build as B, common3 as K, evalcore as EV, ssm as S, fit as FT, data as D
from labs.football.phase4.player import keynum as KN

OUT = ROOT / "labs" / "audit" / "phase4"
MOFF, TN = EV.MOFF, EV.TN
res = {}
# (1) own rescoring of saved E53
d = pd.read_parquet(ROOT / "artifacts" / "predictions" / "NFL-E53.parquet")
y = d.y.to_numpy(int)
def ls(c): P = np.stack(d["pmf__" + c].to_numpy()); return -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))
t = pd.to_datetime(d.event_time); wk = (t.dt.year.astype(str) + "-" + t.dt.strftime("%V")).to_numpy()
def boot(diff, cl, B_=4000, seed=3):
    _, inv = np.unique(cl, return_inverse=True); s = np.bincount(inv, weights=diff); c = np.bincount(inv).astype(float)
    j = np.random.default_rng(seed).integers(0, len(s), (B_, len(s))); b = s[j].sum(1) / c[j].sum(1)
    return [float(diff.mean()), *map(float, np.percentile(b, [2.5, 97.5]))]
L = {c: ls(c) for c in ("gauss", "key", "key5", "skellam")}
res["saved_rescore"] = {f"{a}-{b}": {"week": boot(L[a] - L[b], wk), "game": boot(L[a] - L[b], np.arange(len(y)).astype(str)), "season": boot(L[a] - L[b], d.season.astype(str).to_numpy())}
                        for a, b in (("key", "gauss"), ("key", "skellam"), ("key", "key5"))}
res["by_season"] = {int(s): float((L["key"] - L["gauss"])[d.season.to_numpy() == s].mean()) for s in sorted(d.season.unique())}
res["n"] = len(y)
# (2) fairer comparators
g, ym, run = KN.setup()
trs = K.season_mask(g, KN.FIT); te = K.season_mask(g, KN.LOOK)
r, r5 = KN.ratios(K.ssm_pmfs(run, g, trs)[0], ym[trs])
W, MM, VM, MT, VT = EV.comp_arrays([run["comps"][i] for i in np.where(trs)[0]]); p = run["params"]
def gm(sel, sm):
    W, MM, VM, MT, VT = EV.comp_arrays([run["comps"][i] for i in np.where(sel)[0]])
    return EV.gaussian_mix(W, MM, VM, MT, VT, sm, p["s_t"])[0]
grid = np.linspace(0.6, 1.6, 21) * p["s_m"]
def lsc(P, yy): return -np.log(np.clip(P[np.arange(len(yy)), yy + MOFF], 1e-12, 1))
tr_ls = {float(s): lsc(gm(trs, s), ym[trs]).mean() for s in grid}
sbest = min(tr_ls, key=tr_ls.get)
res["scale"] = {"s_m_frozen": float(p["s_m"]), "s_m_best_2008_17": sbest, "train_ls_frozen": float(tr_ls[min(tr_ls, key=lambda s: abs(s - p["s_m"]))]), "train_ls_best": float(tr_ls[sbest])}
P_g = gm(te, p["s_m"]); P_gs = gm(te, sbest); yt = ym[te]
# reweight fitted on the rescaled Gaussian (fair: same one dispersion parameter + lattice terms)
trP = gm(trs, sbest); rs, rs5 = KN.ratios(trP, ym[trs])
P_key_s = KN.apply(P_gs, rs); P_key = KN.apply(P_g, r)
# smoothed reweight: parametric on key numbers only plus scale
P_key5s = KN.apply(P_gs, rs5)
cl = K.cluster(g, te)
cmp_ = {"gauss": lsc(P_g, yt), "gauss_scaletuned": lsc(P_gs, yt), "key": lsc(P_key, yt), "key_on_scaletuned": lsc(P_key_s, yt), "key5_on_scaletuned": lsc(P_key5s, yt)}
res["levels"] = {k: float(v.mean()) for k, v in cmp_.items()}
res["diffs"] = {f"{a}-{b}": {"week": boot(cmp_[a] - cmp_[b], cl)} for a, b in (("gauss_scaletuned", "gauss"), ("key", "gauss_scaletuned"), ("key_on_scaletuned", "gauss_scaletuned"), ("key_on_scaletuned", "key5_on_scaletuned"), ("key", "key_on_scaletuned"))}
# residual-pmf comparator: empirical distribution of (y - model mean) over 2008-17 shifted to each game's mean (nonparametric lattice-aware, no key-number structure beyond what mean offsets keep)
mean_tr = (EV.comp_arrays([run["comps"][i] for i in np.where(trs)[0]])[0] * EV.comp_arrays([run["comps"][i] for i in np.where(trs)[0]])[1]).sum(1)
mean_te = (lambda a: (a[0] * a[1]).sum(1))(EV.comp_arrays([run["comps"][i] for i in np.where(te)[0]]))
res["mean_bias"] = {"fit_resid_mean": float((ym[trs] - mean_tr).mean()), "look_resid_mean": float((yt - mean_te).mean()), "look_resid_sd": float((yt - mean_te).std()), "fit_resid_sd": float((ym[trs] - mean_tr).std())}
# (3) leakage: scramble scores of 2003+ and rerun filter
g2 = g.copy(); rng = np.random.default_rng(1)
late = (g2.season >= 2003).to_numpy()
for c in ("home_score", "away_score"):
    v = g2[c].to_numpy().copy(); v[late] = rng.permutation(v[late]); g2[c] = v
cfg = FT.VARIANTS["noqb"]; par = B.theta("noqb", 2017); picks = B.base()[1]
o = S.run(g2, par, picks, epa=B.epa() if cfg["epa"] else None, split=cfg["split"], cand=None, collect=True, use_qb=cfg["use_qb"], score_from=2006, score_to=2017)
sel = (g.season <= 2002).to_numpy()
res["leak"] = {"n_early": int(sel.sum()), "max_abs_diff_mm": float(np.nanmax(np.abs(np.asarray(o["mm"])[sel] - run["pred"].mm.to_numpy()[sel]))),
               "max_abs_diff_vm": float(np.nanmax(np.abs(np.asarray(o["vm"])[sel] - run["pred"].vm.to_numpy()[sel]))),
               "power_late_mm": float(np.nanmax(np.abs(np.asarray(o["mm"])[~sel] - run["pred"].mm.to_numpy()[~sel])))}
(OUT / "keynum_audit.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
