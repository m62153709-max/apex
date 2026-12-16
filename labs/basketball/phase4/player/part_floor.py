"""BB-E65 how much participation error is irreducible given the report: (i) per-status-class loss and share of total,
(ii) class-conditional entropy H(p_class) (what the report alone buys), (iii) learning-curve extrapolation of the full model
(power law a + b n^-c) for the Questionable/Doubtful classes. Validation seasons only (2023-24); no test data touched."""
import json
import numpy as np, pandas as pd
from scipy.optimize import curve_fit
from labs.basketball.phase4.player import common as C

CLS = {0: "unlisted", 1: "Out", 2: "Doubtful", 3: "Questionable", 4: "Probable", 5: "Available"}


def main():
    f = C.load(); y = f.played.to_numpy(); st = f.status.to_numpy(int)
    cfg = json.load(open(C.OUT / "frozen_part.json"))["full"]
    cols = C.cols_of(C.ALL); X = f[cols].to_numpy(np.float32)
    rng = np.random.default_rng(7)
    out = {}
    for s in C.VAL:
        te = (f.season == s).to_numpy()
        tr_all = ((f.season >= 2019) & (f.season < s)).to_numpy()
        # sample by date blocks to keep chronology-agnostic subsample of games
        dates = f.date.to_numpy()
        ud = np.unique(dates[tr_all]); 
        for frac in (0.0625, 0.125, 0.25, 0.5, 1.0):
            path = C.OUT / f"floor_{s}_{frac}.npy"
            if not path.exists():
                sel = set(rng.choice(ud, size=max(int(len(ud) * frac), 5), replace=False)) if frac < 1 else set(ud)
                tr = tr_all & np.isin(dates, list(sel))
                p = C.clf(cfg).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                p = np.where(st[te] == 1, np.minimum(p, 0.01), p)
                np.save(path, p)
            p = np.load(path); l = C.ll_each(y[te], p)
            ntr = int(tr_all.sum() * frac)
            for c in CLS:
                m = st[te] == c
                out.setdefault(c, {}).setdefault(frac, []).append((s, ntr, int(m.sum()), float(l[m].sum()), float(y[te][m].sum())))
    res = {}
    for c, name in CLS.items():
        row = {}
        for frac, v in out[c].items():
            n = sum(a[2] for a in v); row[frac] = {"loss": sum(a[3] for a in v) / n, "n_eval": n, "n_train": int(np.mean([a[1] for a in v])), "rate": sum(a[4] for a in v) / n}
        pbar = row[1.0]["rate"]
        H = -(pbar * np.log(pbar) + (1 - pbar) * np.log(1 - pbar)) if 0 < pbar < 1 else 0.0
        xs = np.array([row[f]["n_train"] for f in sorted(row)], float); ys = np.array([row[f]["loss"] for f in sorted(row)])
        try:
            popt, _ = curve_fit(lambda n, a, b, cc: a + b * n ** (-cc), xs, ys, p0=[ys[-1] * 0.9, 1.0, 0.3], bounds=([0, 0, 0.01], [2, 1e4, 2]), maxfev=20000)
            floor = float(popt[0])
        except Exception:
            floor = float("nan")
        res[name] = {"n_eval": row[1.0]["n_eval"], "play_rate": pbar, "entropy_class_only": float(H), "loss_full": row[1.0]["loss"],
                     "extrapolated_floor": floor, "curve": {str(k): v["loss"] for k, v in row.items()}}
    tot = sum(r["n_eval"] * r["loss_full"] for r in res.values())
    for r in res.values():
        r["share_of_total_loss"] = r["n_eval"] * r["loss_full"] / tot
    json.dump(res, open(C.OUT / "floor.json", "w"), indent=1)
    for k, r in res.items():
        print(f"{k:13s} n={r['n_eval']:6d} rate={r['play_rate']:.3f} H_class={r['entropy_class_only']:.4f} loss={r['loss_full']:.4f} floor~{r['extrapolated_floor']:.4f} share={r['share_of_total_loss']:.3f}")


if __name__ == "__main__":
    main()
