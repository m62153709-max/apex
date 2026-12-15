"""Phase III audit: NFL team workstream. (1) Kalman filter future-perturbation test; (2) independent rescoring of
NFL-E32..E39 from saved predictions; (3) NFL-E36 key-number reweight: out-of-sample checks with own fits.
  uv run python -m labs.audit.phase3.nfl_team_audit"""
import json
import numpy as np
import pandas as pd
from apex import ROOT, experiment as X
from labs.football.phase3.team import build as B, ssm as S, fit as FT, data as D

OUT = ROOT / "labs" / "audit" / "phase3"
rng = np.random.default_rng(11)
res = {}

# ---- (1) filter leak test: permute all scores of games after the cut; predictions for earlier games must not move
g, picks = B.base()
p = B.theta("full", 2017)
cfg = FT.VARIANTS["full"]
o0 = S.run(g, p, picks, collect=True, use_qb=cfg["use_qb"], score_from=2006, score_to=2017)
cut = "season>=2022"
late = (g.season >= 2022).to_numpy()
g2 = g.copy()
idx = np.where(late & g.played.to_numpy())[0]
hs = g2.home_score.to_numpy(float).copy(); as_ = g2.away_score.to_numpy(float).copy()
perm = rng.permutation(idx)
hs[idx], as_[idx] = hs[perm] + 7, as_[perm] + 3     # permute and shift
g2["home_score"], g2["away_score"] = hs, as_
o1 = S.run(g2, p, picks, collect=True, use_qb=cfg["use_qb"], score_from=2006, score_to=2017)
early = ~late
d = {k: float(np.nanmax(np.abs(o0[k][early] - o1[k][early]))) for k in ("mm", "vm", "mt", "vt")}
dl = {k: float(np.nanmax(np.abs(o0[k][late] - o1[k][late]))) for k in ("mm", "mt")}
res["filter_leak"] = {"cut": str(cut), "n_early": int(early.sum()), "n_late_perturbed": int(len(idx)),
                      "max_abs_change_early": d, "max_abs_change_late_(power)": dl}
print(res["filter_leak"])

# ---- (2)/(3) E36
m, df = X.load("NFL-E36")
df["y"] = df.y.astype(int)
def pm(c): return np.stack(df[c].to_numpy()).astype(float)
G, K, Dd = pm("pmf__ssm_gauss"), pm("pmf__ssm_key"), pm("pmf__ssm_disc")
y = df.y.to_numpy()
ls = lambda P: -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))
cl = (df.season.astype(str) + "_" + df.event_id.str[5:7]).to_numpy()
def boot(d, cl, B_=3000, seed=3):
    _, inv = np.unique(cl, return_inverse=True)
    s, c = np.bincount(inv, weights=d), np.bincount(inv).astype(float)
    j = np.random.default_rng(seed).integers(0, len(s), (B_, len(s)))
    b = s[j].sum(1) / c[j].sum(1)
    return {"mean": float(d.mean()), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5)), "n": int(len(d)), "k": int(len(s))}
T = (df.split == "test").to_numpy(); V = ~T
res["E36_rescore"] = {}
for nm, P in (("key", K), ("disc", Dd)):
    d = ls(P) - ls(G)
    res["E36_rescore"][f"test_{nm}_minus_gauss_ls"] = boot(d[T], cl[T])
    res["E36_rescore"][f"val_{nm}_minus_gauss_ls"] = boot(d[V], cl[V])
res["E36_rescore"]["test_ls_gauss_mean"] = float(ls(G)[T].mean())
by = {int(s): float((ls(K) - ls(G))[T & (df.season == s).to_numpy()].mean()) for s in sorted(df.season[T].unique())}
res["E36_rescore"]["key_minus_gauss_by_test_season"] = by
# empirical key mass vs predicted on test
mo = 90
for k in (3, 6, 7, 10, 14):
    sel = T
    res["E36_rescore"][f"P(|m|={k}) obs/gauss/key"] = [float((np.abs(y[sel] - mo) == k).mean()),
        float((G[sel][:, mo + k] + G[sel][:, mo - k]).mean()), float((K[sel][:, mo + k] + K[sel][:, mo - k]).mean())]
# own reweight: fitted ONLY on validation 2018-21 rows (Gaussian pmf vs outcome), same recipe, applied to test
def reweight(Gtr, ytr, Gap, cap=28, add=0.5, smooth=0):
    cnt = np.bincount(ytr, minlength=181) + add
    ex = Gtr.sum(0) + add
    r = (cnt / cnt.sum()) / (ex / ex.sum())
    r[np.abs(np.arange(181) - mo) > cap] = 1
    out = Gap * r[None]
    return out / out.sum(1, keepdims=True)
K2 = reweight(G[V], y[V], G[T])
res["E36_rescore"]["own_reweight_fit_on_val_only_test_minus_gauss"] = boot(-np.log(K2[np.arange(T.sum()), y[T]]) - ls(G)[T], cl[T])
# symmetric lattice version: pool +m and -m (fewer parameters)
def sym(Gtr, ytr, Gap):
    cnt = np.bincount(ytr, minlength=181) + 0.5; cnt = cnt + cnt[::-1]
    ex = Gtr.sum(0) + 0.5; ex = ex + ex[::-1]
    r = cnt / ex * ex.sum() / cnt.sum()
    r[np.abs(np.arange(181) - mo) > 28] = 1
    o = Gap * r[None]; return o / o.sum(1, keepdims=True)
K3 = sym(G[V], y[V], G[T])
res["E36_rescore"]["own_symmetric_reweight_val_only_test_minus_gauss"] = boot(-np.log(K3[np.arange(T.sum()), y[T]]) - ls(G)[T], cl[T])
# Key-number-only reweight (3,6,7,10,14 and neighbours) from raw margins pre-2018 (outside the pmf machinery) 
games = D.games()
mg = (games.home_score - games.away_score)[(games.season.between(2006, 2017)) & games.played].astype(int).to_numpy()
fr = np.bincount(np.clip(mg + mo, 0, 180), minlength=181) / len(mg)
res["raw_margin_freq_2006_17"] = {str(k): float(fr[mo + k] + fr[mo - k]) for k in (1, 2, 3, 4, 6, 7, 10, 14)}
# in-sample (fit on test itself) upper bound, to size the overfit possibility
K4 = reweight(G[T], y[T], G[T])
res["E36_rescore"]["INSAMPLE_fit_on_test_itself_minus_gauss"] = boot(-np.log(K4[np.arange(T.sum()), y[T]]) - ls(G)[T], cl[T])
# does the gain come only from ties/lattice: ls on non-key margins
nk = ~np.isin(np.abs(y - mo), (3, 6, 7, 10, 14))
res["E36_rescore"]["key_minus_gauss_ls_on_nonkey_margins_test"] = float((ls(K) - ls(G))[T & nk].mean())
res["E36_rescore"]["key_minus_gauss_ls_on_key_margins_test"] = float((ls(K) - ls(G))[T & ~nk].mean())
res["E36_rescore"]["share_key_margins_test"] = float((~nk)[T].mean())
json.dump(res, open(OUT / "nfl_team_audit.json", "w"), indent=1)
print(json.dumps(res, indent=1))
