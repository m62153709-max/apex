"""Leakage perturbation for stint RAPM: randomise points of all stints of months >= M0; the rating paths used for month <= M0 (ridge,
box-prior, Kalman) must be unchanged (they may use only strictly earlier months). `uv run python -m labs.audit.phase3_bb.leak_lineup`"""
import json
import pickle
from pathlib import Path
import numpy as np
from labs.basketball.phase3.lineup import obs as O, rapm as R
from labs.basketball.phase3.lineup.stints import OUT

M0 = "2025-12"


def main():
    blob = pickle.load(open(OUT / "obs_monthly.pkl", "rb"))
    bx = pickle.load(open(OUT / "boxfeat.pkl", "rb"))
    D = R.Data(blob)
    box = R.Box(bx, D)
    rng = np.random.default_rng(9)
    y2 = blob["y"].copy()
    late = (blob["meta"].month.to_numpy() >= M0)
    y2[late] = rng.permutation(y2[late])
    mo2 = O.monthly(blob["ids"], blob["X"], y2, blob["w"], blob["meta"])
    blob2 = {**blob, "y": y2, "monthly": mo2}
    D2 = R.Data(blob2)
    box2 = R.Box(bx, D2)
    only = {m for m in D.months if "2025-09" <= m <= M0}
    res = {"n_late_obs_perturbed": int(late.sum()), "months_checked": sorted(only)}
    a = R.ridge_path(D, 3000, 24, only=only)
    b = R.ridge_path(D2, 3000, 24, only=only)
    res["ridge_max_abs"] = float(max(np.abs(a[m] - b[m]).max() for m in a))
    a, pa = R.bpm_prior_path(D, box, 3000, 3000, 24, only=only)
    b, pb = R.bpm_prior_path(D2, box2, 3000, 3000, 24, only=only)
    res["bpm_max_abs"] = float(max(np.abs(a[m] - b[m]).max() for m in a))
    ka, _ = R.kalman_path(D, box, 1.8, 0.03, 0.05, 0.0, 0.0, until=M0)
    kb, _ = R.kalman_path(D2, box2, 1.8, 0.03, 0.05, 0.0, 0.0, until=M0)
    res["kalman_max_abs_months_le_M0"] = float(max(np.abs(ka[m] - kb[m]).max() for m in ka))
    res["kalman_months"] = len(ka)
    D2.sigma2 = D.sigma2
    kc, _ = R.kalman_path(D2, box2, 1.8, 0.03, 0.05, 0.0, 0.0, until=M0)
    res["kalman_max_abs_with_sigma2_held_equal"] = float(max(np.abs(ka[m] - kc[m]).max() for m in ka))
    res["sigma2_original_vs_perturbed"] = [D.sigma2, D2.sigma2]
    res["perturbation_effective_month_after"] = float(np.abs(R.ridge_path(D, 3000, 24, only={"2026-03"})["2026-03"] - R.ridge_path(D2, 3000, 24, only={"2026-03"})["2026-03"]).max())
    print(res)
    Path("labs/audit/phase3_bb/leak_lineup.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
