"""MATH-E31 (synthesis, no new predictions): drift/innovation variance by sport from the E26-E30 frozen fits.

Per-game steady-state Kalman quantities for a team observed through noisy games:
  obs noise of a single team rating from one game  r_eff = r  (Gaussian; the opponent contributes through P_j, ignored here)
  steady-state posterior variance P solves  P = (P_pred) r/(P_pred + r),  P_pred = P + q   =>  P = (-q + sqrt(q^2+4 q r))/2
  gain K = (P+q)/(P+q+r);  effective memory in games ~ (2-K)/K  (EWMA with weight K).
Logistic sports use r_eff = 1/(p(1-p)) = 4 at p=1/2.  Standard errors: Laplace posterior sd of log q (E41-E44 files).
"""
import json
import math

import numpy as np

from labs.mathematics.phase3 import common3 as C, data as D
from labs.mathematics.phase3.exp_dynamic import EID

out = {}
for sp in ("nba", "nfl", "mlb", "atp", "wta"):
    fb = json.loads((C.RES / f"{EID[sp]}_fits.json").read_text())["B"]["kf_dyn"]
    fa = json.loads((C.RES / f"{EID[sp]}_fits.json").read_text())["A"]["kf_dyn"]
    d, names = D.load(sp)
    long = np.concatenate([d.a.to_numpy(), d.b.to_numpy()])
    seas = np.concatenate([d.season.to_numpy(), d.season.to_numpy()])
    cnt = np.bincount(long * 10000 + (seas % 10000)) if False else None
    import pandas as pd
    g = pd.DataFrame({"t": long, "s": seas}).groupby(["t", "s"]).size()
    G = float(g[g >= 5].mean())
    r_eff = fb["r"] if sp in ("nba", "nfl", "mlb") else 4.0
    q = fb["q"]
    P = (-q + math.sqrt(q * q + 4 * q * r_eff)) / 2
    K = (P + q) / (P + q + r_eff)
    row = {"q_per_game": q, "q_trainA": fa["q"], "r": fb["r"], "rho": fb["rho"], "tau": fb["tau"], "games_per_team_season": G,
           "q_per_season": q * G, "tau_offseason": fb["tau"], "q_over_r_eff": q / r_eff, "gain_K": K,
           "effective_memory_games": (2 - K) / K, "memory_in_seasons": (2 - K) / K / G,
           "drift_share_of_between_season_change": q * G / (q * G + fb["tau"])}
    pu = C.RES / f"{EID[sp]}_paramunc.json"
    if pu.exists():
        row["log_q_sd_laplace"] = json.loads(pu.read_text())["theta_sd"]["q"]
    out[sp] = row
    print(sp, {k: round(v, 5) for k, v in row.items()})
C.jdump(out, C.RES / "MATH-E31_drift_structure.json")
