"""Save NFL-E51 (simulator joint vs copula), E52 (copula/mixture vs independence, PIT 16-cell) and E53 (key-number out-of-era replication).
uv run python -m labs.football.phase4.player.save_dep_key"""
import json
import warnings

import numpy as np
import pandas as pd

from apex import experiment
from labs.football.phase3.team import common3 as K, evalcore as EV
from labs.football.phase4.player import common4 as C
from labs.football.phase4.player import depcore as D
from labs.football.phase4.player import keynum as KN

warnings.filterwarnings("ignore")
RUN = "uv run python -m labs.football.phase4.player.save_dep_key"
DS = {"sources": ["nflverse stats_player", "pbp", "schedules"], "n_train": 0, "n_val": 0}


def e51():
    T = pd.read_parquet(C.OUT / "dep_sim_test.parquet")
    R = json.loads((C.OUT / "dep_sim_results.json").read_text())
    f = pd.DataFrame({"event_id": T.tag + "|" + T.ev1 + "|" + T.ev2, "event_time": T.date, "season": T.season, "split": "test", "y": T.y.astype(float),
                      "p__independent": T.p_ind.clip(0.01, 0.99), "p__gaussian_copula": T.p_gc.clip(0.01, 0.99), "p__simulation": T.p_sim.clip(0.01, 0.99), "group__pos": T.tag})
    b = R["binary_both_above"]
    txt = (f"Joint exceedance (both above own simulated medians), conditional on both playing, test n={len(f)}. Binary log loss: simulation minus independence {b['sim_ind']['mean']:+.4f} "
           f"[{b['sim_ind']['ci95'][0]:+.4f},{b['sim_ind']['ci95'][1]:+.4f}] (reproduces NFL-E31); Gaussian copula (one correlation per pair type, walk-forward ML on earlier 4-cell tables) minus independence "
           f"{b['gc_ind']['mean']:+.4f} [{b['gc_ind']['ci95'][0]:+.4f},{b['gc_ind']['ci95'][1]:+.4f}]; simulation minus copula {b['sim_gc']['mean']:+.4f} [{b['sim_gc']['ci95'][0]:+.4f},{b['sim_gc']['ci95'][1]:+.4f}]. "
           "4-cell categorical log score simulation minus copula by type: " + "; ".join(f"{t} {R[t]['sim_gc']['mean']:+.4f} [{R[t]['sim_gc']['ci95'][0]:+.4f},{R[t]['sim_gc']['ci95'][1]:+.4f}]" for t in ("rec_recyds", "car_rushyds", "qb_rec")) +
           f"; pooled {R['all']['sim_gc']['mean']:+.4f}. Rho by type (2026 fit): " + ", ".join(f"{t} {R[t]['rho']['2026']:.2f}" for t in ("rec_recyds", "car_rushyds", "qb_rec")) + ". "
           "Reading: NFL-E31's -0.068 vs independence is almost entirely mechanical dependence that one correlation parameter captures; the simulator adds about 0.001 log loss beyond the copula.")
    meta = {"id": "NFL-E51", "agent": "football", "sport": "nfl", "phase": 4, "title": "Within-game joint exceedance: structural simulator vs Gaussian copula vs independence", "hypothesis_ids": ["NFL-H42"],
            "task": "binary", "dataset": {**DS, "n_test": len(f), "train_period": "copula rho: 2020-(s-1) pair tables", "val_period": "2020-2021 (rho warm start)", "test_period": "2022-2026 (previously examined seasons, L0)"},
            "models": {"independent": {"description": "product of simulated marginal exceedance probabilities", "params": {}, "complexity": "low"},
                       "gaussian_copula": {"description": "Gaussian copula on the same marginal exceedance probabilities, rho per pair type fitted walk-forward", "params": {}, "complexity": "low"},
                       "simulation": {"description": "Phase III simulated joint exceedance", "params": {}, "complexity": "high"}},
            "baseline": "gaussian_copula", "primary": "simulation", "status": "Inconclusive", "interpretation": txt,
            "weaknesses": "L0 seen seasons. Only three pair types have simulator joints saved. Pair cells use each pair's own simulated medians; 1200-sim Monte Carlo noise in the simulator probability (sd about 0.014) is not removed. Copula rho fitted on 2020-21 first (two seasons).",
            "next_action": "Treat dependence as copula-on-marginals; simulator joint not needed for it.", "run_command": RUN, "n_variants_tried": 3 * 5 + 6, "selection_data": "2020-2021 pairs (rho)", "minimum_effect": "0.003 log loss"}
    experiment.save(meta, f)
    print("E51", meta["status"], flush=True)


def e52():
    r = json.loads((C.OUT / "dep_l0_results.json").read_text())
    l1 = json.loads((C.OUT / "dep_l1_results.json").read_text())
    T = pd.read_parquet(C.OUT / "dep_test_cells.parquet")
    Tb = D.tables()
    pm_ind = np.full(16, 1 / 16)
    rows_gc, rows_mx = [], []
    for pt, s in zip(T.ptype, T.season):
        p = r["pairs"][pt]["params"][str(int(s))]
        rows_gc.append(Tb[int(np.argmin(np.abs(D.RHOS - p["rho"])))])
        w, r1, r2 = p["mix"]
        rows_mx.append(w * Tb[int(np.argmin(np.abs(D.RHOS - r1)))] + (1 - w) * Tb[int(np.argmin(np.abs(D.RHOS - r2)))])
    f = pd.DataFrame({"event_id": T.ptype + "|" + T.ev1 + "|" + T.ev2, "event_time": T.date, "season": T.season.astype(int), "split": "test", "y": T.cell.astype(float),
                      "pmf__independent": [pm_ind] * len(T), "pmf__gaussian_copula": [x / x.sum() for x in rows_gc], "pmf__mixture": [x / x.sum() for x in rows_mx], "group__pos": T.ptype})
    L0 = "; ".join(f"{k} GC-ind {v['gc_ind_ls']['mean']:+.4f} [{v['gc_ind_ls']['ci95'][0]:+.4f},{v['gc_ind_ls']['ci95'][1]:+.4f}] (Holm {v['holm_gc_ind']:.3f}), mix-GC {v['mix_gc_ls']['mean']:+.4f}, energy GC-ind {v['gc_ind_es']['mean']:+.4f}"
                   for k, v in r["pairs"].items())
    L1 = "; ".join(f"{k} GC-ind {v['gc_ind_ls']['mean']:+.4f} [{v['gc_ind_ls']['ci95'][0]:+.4f},{v['gc_ind_ls']['ci95'][1]:+.4f}] (Holm {v['holm_gc_ind']:.3f}), mix-GC {v['mix_gc_ls']['mean']:+.4f}, rho frozen {v['rho_frozen']:.2f} vs in-window {v['rho_in_window']:.2f}, n={v['n']}"
                   for k, v in l1["pairs"].items())
    txt = (f"PIT-quartile 16-cell categorical log score (marginals = simulator's 39 quantiles, randomised PIT), conditional on playing, test 2022-2026 n={len(f)}; baseline independence (ln16=2.7726). Gaussian copula minus independence per pair type (walk-forward rho): {L0}. "
           f"OUT-OF-ERA L1 (2008-2011 box scores, parameters frozen from 2012-2017, one look; receiving pairs effectively 2010-2011 because targets are not recorded before 2009): {L1}. "
           "Mixture (two Gaussian copulas) adds at most 0.006 (carries x rush yards) over one Gaussian copula and nothing for most pairs. wr1 x wr2 and QB attempts x RB1 carries are near independent.")
    meta = {"id": "NFL-E52", "agent": "football", "sport": "nfl", "phase": 4, "title": "Within-game dependence: Gaussian copula and mixture vs independence (L0 2022-26 and L1 2008-11)", "hypothesis_ids": ["NFL-H42"],
            "task": "count", "dataset": {**DS, "n_test": len(f), "train_period": "2018-(s-1) PIT tables", "val_period": "2018-2021 (rho fit)", "test_period": "2022-2026 (previously examined seasons, L0); L1 2008-2011 reported in text"},
            "models": {"independent": {"description": "uniform 4x4 PIT grid", "params": {}, "complexity": "low"}, "gaussian_copula": {"description": "Gaussian copula, rho per pair type, walk-forward ML", "params": {}, "complexity": "low"},
                       "mixture": {"description": "two-component Gaussian copula mixture", "params": {}, "complexity": "medium"}},
            "baseline": "independent", "primary": "gaussian_copula", "status": "Preliminary", "interpretation": txt,
            "weaknesses": "L0 seen seasons; PITs of discrete counts are randomised; pairs from the same game are correlated (clusters by game and date used). L1 box-score marginals are a simple EW-mean bin model, not the simulator. Pooled over pair types for the record; per-type Holm in text.",
            "next_action": "Independent audit; use copula on marginals as the reference for any dependence claim.", "run_command": RUN, "n_variants_tried": 8 * (5 + 1 + 1) + 5 * 2, "selection_data": "2018-2021 PIT tables", "minimum_effect": "0.005 log score"}
    experiment.save(meta, f)
    print("E52", flush=True)


def e53():
    g, ym, run = KN.setup()
    j = json.loads(KN.RATIO.read_text())
    r, r5 = np.array(j["ratio"]), np.array(j["ratio5"])
    sel = K.season_mask(g, KN.LOOK)
    P, _ = KN.models(run, g, sel, r, r5)
    res = json.loads((C.OUT / "keynum_final_2000_02.json").read_text())
    d = g[sel]
    f = pd.DataFrame({"event_id": d.game_id.to_numpy(), "event_time": d.gameday.to_numpy(), "season": d.season.to_numpy(), "split": "test", "y": (ym[sel] + KN.MOFF).astype(float)})
    for k, p in P.items():
        f["pmf__" + k] = list(p / p.sum(1, keepdims=True))
    df = res["diff"]
    fm = lambda k: f"{df[k]['ls']['mean']:+.4f} [{df[k]['ls']['ci95'][0]:+.4f},{df[k]['ls']['ci95'][1]:+.4f}]"
    txt = (f"ONE look, seasons 2000-2002 (untouched, n={res['n']} games incl. playoffs; 1999 filter warm-up; 2003-2005 excluded and left untouched). Base = Phase III QB-less state-space filter (parameters frozen 2006-2017); reweight ratios fitted ONLY on 2008-2017 predictions and frozen (hash in FROZEN_keynum.md). "
           f"Margin log score: key-number reweight minus discretised Gaussian {fm('key-gauss')} (pre-registered minimum -0.02; NFL-E36 on 2022-26 was -0.127); minus moment-matched Skellam {fm('key-skellam')} (Holm {res['holm']['key-skellam']:.4f}); minus five-key parametric model {fm('key-key5')} (Holm {res['holm']['key-key5']:.4f}). "
           f"Skellam minus Gaussian {df['skellam-gauss']['ls']['mean']:+.5f} (smooth discrete families add nothing). Five-key model minus Gaussian {df['key5-gauss']['ls']['mean']:+.4f}. Levels: Gaussian {res['levels']['gauss']['ls']:.4f}, reweight {res['levels']['key']['ls']:.4f}, Skellam {res['levels']['skellam']['ls']:.4f}, five-key {res['levels']['key5']['ls']:.4f}. "
           f"CRPS reweight minus Gaussian {df['key-gauss']['crps']['mean']:+.4f} [{df['key-gauss']['crps']['ci95'][0]:+.4f},{df['key-gauss']['crps']['ci95'][1]:+.4f}]; win log loss change {df['key-gauss']['ll']['mean']:+.5f} (none). "
           f"Frequency of |margin|=3 / 7: 2000-02 {res['freq']['3']:.3f}/{res['freq']['7']:.3f}, fit window 2008-17 {res['freq_fit_2008_17']['3']:.3f}/{res['freq_fit_2008_17']['7']:.3f}, 2022-26 {res['freq_test_2022_26']['3']:.3f}/{res['freq_test_2022_26']['7']:.3f}; Gaussian expects {res['exp_freq_gauss']['3']:.3f}/{res['exp_freq_gauss']['7']:.3f}, reweight {res['exp_freq_key']['3']:.3f}/{res['exp_freq_key']['7']:.3f}. "
           "Interpretation: the lattice structure of NFL margins is stable across 20+ years; the gain is a recalibration of a lattice-blind Gaussian and is not a better game model (win probability unchanged).")
    meta = {"id": "NFL-E53", "agent": "football", "sport": "nfl", "phase": 4, "title": "Key-number margin pmf: out-of-era replication on 2000-2002 vs Gaussian, Skellam and five-key baselines", "hypothesis_ids": ["NFL-H43"],
            "task": "count", "dataset": {**DS, "n_test": len(f), "train_period": "reweight fit 2008-2017 (filter parameters 2006-2017)", "val_period": "none", "test_period": "2000-2002 (out-of-era L1, one look; backward in time)"},
            "models": {"gauss": {"description": "discretised Gaussian from the QB-less state-space filter", "params": {}, "complexity": "low"},
                       "key": {"description": "empirical per-margin reweight fitted 2008-2017, frozen", "params": {}, "complexity": "medium"},
                       "key5": {"description": "five key-number multipliers (3,6,7,10,14)", "params": {}, "complexity": "low"},
                       "skellam": {"description": "moment-matched Skellam", "params": {}, "complexity": "low"}},
            "baseline": "gauss", "primary": "key", "status": "Preliminary", "interpretation": txt,
            "weaknesses": "Out-of-era is backward in time, not prospective: rules (extra point 2015, kickoffs), scoring and style drift. Filter warm-up used 1999 data and the 2000-2002 games before each prediction (predict-then-update). Only 3 seasons (785 games). QB-less base; no market data. Status cannot exceed Preliminary (author) and nothing is Validated.",
            "next_action": "Independent audit of the frozen replication; candidate recalibration layer for an exact-margin product (not in nfl-v2.0).", "run_command": RUN,
            "n_variants_tried": 5, "selection_data": "2008-2017 fit; 2018-2021 code check only", "minimum_effect": "-0.02 log score"}
    experiment.save(meta, f)
    print("E53", flush=True)


if __name__ == "__main__":
    e51(); e52(); e53()
