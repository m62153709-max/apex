"""Per-fold baseline rates/dispersions (extended-grid simple model with team opponent factor) for ALL rows of folds 2023-2027,
used as input of the GAM/QR and copula experiments. Writes rates_{stat}_{s}.npz (rate per minute incl. context, phi, dk). No scoring here."""
import numpy as np
from labs.basketball.phase4.player import common as C, perf_engine as E

STAT6 = E.STATS + ["pts3"]


def main():
    f = E.load()
    f["pts3"] = f["pts"] - 3 * f["fg3m"]
    smin = E.ew_pre(f, f["min"].to_numpy(float)[:, None], E.DEC_NEW)[:, 0, :]
    for stat in STAT6:
        y = f[stat].to_numpy(float)
        ser = {"raw": E.ew_pre(f, y[:, None], E.DEC_NEW)[:, 0, :], "min": smin}
        for s in range(2023, 2028):
            path = C.OUT / f"rates_{stat}_{s}.npz"
            if path.exists():
                continue
            tr = ((f.season >= 2017) & (f.season < s)).to_numpy(); ev = (f.season == s).to_numpy()
            rate, phi, dk = E.fit_variant(f, stat, tr, ev, "raw", "team", E.DEC_NEW, ser)
            np.savez(path, rate=rate.astype(np.float32), phi=phi.astype(np.float32), dk=np.array(dk))
            print(stat, s, dk, flush=True)


if __name__ == "__main__":
    main()
