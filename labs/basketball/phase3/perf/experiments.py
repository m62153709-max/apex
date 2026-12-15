"""Save BB-E29..E33 (unconditional per-stat count distributions) via apex.experiment.save.
Baseline = strongest simple model (tuned shrunk EW rate x same context factor); Phase II boost is a second column."""
import numpy as np, pandas as pd
from apex import experiment
from apex.metrics import paired_bootstrap, pmf_scores
from labs.basketball.phase3.perf import core as C

SPEC = {"pts": ("BB-E29", "decomp", 0.02), "reb": ("BB-E30", "full", 0.008), "ast": ("BB-E31", "full", 0.006),
        "fg3a": ("BB-E32", "full", 0.007), "fg3m": ("BB-E33", "decomp", 0.003)}
VAL, TEST = [2023, 2024], [2025, 2026, 2027]
DESC = {"simple": ("tuned shrunk EW rate x minute nodes x context factor (opponent, pace, environment, usage redistribution), group NB dispersion", 3),
        "p2boost": ("Phase II boosted minutes x boosted rate, NB (re-derived walk-forward)", 8),
        "p2base": ("Phase II tuned shrunk EW rate x minute nodes, NB, no absence adjustment", 2),
        "full": ("Gamma-Poisson local-level filter, role pooling, season discount, context factor, player-specific NB dispersion", 6),
        "decomp": ("attempts (NB filters) x Beta-Binomial make filters (FT, 2P, 3P) convolved to points / 3PM", 8)}
STAT_N = {"pts": "points", "reb": "rebounds", "ast": "assists", "fg3a": "three-point attempts", "fg3m": "three-pointers made"}
N_VARIANTS = 31   # model/ablation configurations whose validation or test score was looked at (see report)


def main():
    for st, (eid, prim, mde) in SPEC.items():
        frames = []
        for s in VAL + TEST:
            o = pd.read_pickle(C.P3 / f"scored_{s}.pkl")
            r = o["rows"]
            d = {"event_id": r.game_id.astype(str) + "_" + r.athlete_id.astype(str), "event_time": r.tip, "season": s,
                 "split": "val" if s in VAL else "test", "y": o["y"][st], "group__appeared": r.played.to_numpy()}
            for nm in ("simple", "p2boost", "p2base", "full", "decomp"):
                if (st, nm) in o["pmf"]:
                    p = np.round(o["pmf"][(st, nm)].astype(float), 6)
                    p /= p.sum(1, keepdims=True)
                    d["pmf__" + nm] = list(p)
            frames.append(pd.DataFrame(d))
        df = pd.concat(frames, ignore_index=True)
        t = df[df.split == "test"]
        y = t.y.to_numpy(float)
        res = {}
        for nm in [c[5:] for c in df.columns if c.startswith("pmf__")]:
            res[nm] = pmf_scores(y, np.stack(t["pmf__" + nm].to_numpy()))[0]
        cl = pd.to_datetime(t.event_time, utc=True).dt.strftime("%Y-%m-%d").to_numpy()
        b1 = paired_bootstrap(res[prim] - res["simple"], cl)
        b2 = paired_bootstrap(res[prim] - res["p2boost"], cl)
        lo, hi = b1["ci95"]
        status = "Rejected" if (b1["mean"] > 0 and lo > 0) else ("Preliminary" if hi < 0 and -b1["mean"] >= mde else "Inconclusive")
        models = {k: {"description": DESC[k][0], "params": {}, "complexity": DESC[k][1]}
                  for k in [c[5:] for c in df.columns if c.startswith("pmf__")]}
        meta = {"id": eid, "agent": "basketball", "sport": "nba", "phase": 3,
                "title": f"NBA player {STAT_N[st]} distribution (unconditional): structured hierarchical dynamic model",
                "hypothesis_ids": ["BB3-H01" if st in ("pts", "fg3m") else "BB3-H02"], "task": "count", "baseline": "simple",
                "primary": prim, "models": models, "status": status, "n_variants_tried": N_VARIANTS,
                "selection_data": "validation seasons 2023-2024 only (walk-forward); test 2025-2027 scored once with frozen spec",
                "dataset": {"sources": ["Phase II research frame (ESPN-derived player boxes, official NBA injury reports)"],
                            "n_train": None, "n_val": int((df.split == "val").sum()), "n_test": int((df.split == "test").sum()),
                            "train_period": "walk-forward, 2017..s-1 for hyperparameters, filters burn in from 2015",
                            "val_period": "2023-2024", "test_period": "2025-2027 (previously examined seasons)",
                            "population": "all candidate player-games; unconditional with Phase II p_play and GBM minute nodes shared by all models"},
                "interpretation": (f"Test CRPS {prim} minus strong simple {b1['mean']:+.5f} [{b1['ci95'][0]:+.5f}, {b1['ci95'][1]:+.5f}]; "
                                   f"minus Phase II boost {b2['mean']:+.5f} [{b2['ci95'][0]:+.5f}, {b2['ci95'][1]:+.5f}]; minimum {mde}."),
                "weaknesses": "Test seasons already seen in Phase I/II (not fresh). Minutes model and p_play are Phase II's and shared; context factor and "
                              "walk-forward refits give the simple baseline the same information. Season 2027 partial. Conditionally independent "
                              "components in the decomposition. Hyperparameters refit per season (Phase II baselines also walk-forward). "
                              "Unaudited.",
                "next_action": "Independent audit; no prospective plugin unless audit and director agree.",
                "run_command": "uv run python -m labs.basketball.phase3.perf.run_folds <seasons> && ...score <season> && ...experiments",
                "ablations": [{"removed": "dynamics (delta=1)", "model": "no_dyn", "note": "validation only, see report"}]}
        experiment.save(meta, df)
        print(eid, status, meta["interpretation"], flush=True)


if __name__ == "__main__":
    main()
