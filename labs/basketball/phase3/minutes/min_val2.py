"""Minutes validation round 2: combine slack with Phase II vacancy features; smaller ridge."""
import json
import numpy as np
from labs.basketball.phase2.exp_player import one_row_per_player
from labs.basketball.phase3.minutes import data as D, mrun as MR
from labs.basketball.phase3.minutes.min_val import load

def main():
    f = load(); y = f["min"].to_numpy(float); p = f.p.to_numpy(); res = {}
    var = {"full_l1e-5": dict(lam=1e-5), "full_l1e-4_vac": dict(lam=1e-4, vacfeat=True), "full_l1e-5_vac": dict(lam=1e-5, vacfeat=True)}
    for s in D.SEASONS_VAL:
        te = (f.season == s).to_numpy(); tr = ((f.season >= 2020) & (f.season < s)).to_numpy()
        keep = one_row_per_player(f[f.season == s]); idx = np.where(te)[0][keep]
        te2 = np.zeros(len(f), bool); te2[idx] = True; ok = te2[te]; pl = f.played.to_numpy()[te2] == 1
        for n, kw in var.items():
            F, _ = MR.run_mixture(f, p, tr, te, **kw); F = F[ok]
            c, cov, _ = MR.scores(y[te2], p[te2], F); cc, _ = MR.cond_scores(y[te2][pl], F[pl])
            res.setdefault(n, {"unc": [], "cond": []}); res[n]["unc"].append(float(c.mean())); res[n]["cond"].append(float(cc.mean()))
        print(s, {k: (round(v["unc"][-1], 4), round(v["cond"][-1], 4)) for k, v in res.items()}, flush=True)
    json.dump(res, open(D.P3 / "min_val2.json", "w"), indent=1)

if __name__ == "__main__":
    main()
