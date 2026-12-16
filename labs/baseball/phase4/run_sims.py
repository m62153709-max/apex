"""Phase IV step 5: run simulations (resume-safe: one npz per split/variant/setting).
  uv run python -m apex.resources run --name mlb_p4_sim -- uv run python -m labs.baseball.phase4.run_sims prep
  ... run_sims select      # validation: choose (u, sigma_g) for S_only
  ... run_sims val         # validation runs of all four information variants with the chosen setting (needed for recalibration)
  ... run_sims test        # TEST RUN (after freeze): one run of the four variants
"""
import json
import sys
import time

import numpy as np

from apex import PROCESSED, experiment
from labs.baseball.phase4 import gameprep as GP
from labs.baseball.phase4.engine import Engine

OUT4 = PROCESSED / "mlb_p4"
VARIANTS = {"full": ("act", True), "S_only": ("proj", True), "L_only": ("act", False), "none": ("proj", False)}
SELECT_GRID = [(u, s) for u in (0.0, 1.0) for s in (0.0, 0.03, 0.06)]
N_SELECT, N_VAL, N_TEST = 600, 1500, {"full": 3000, "S_only": 3000, "L_only": 1500, "none": 1500}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def eval_gids(split):
    _, p = experiment.load("MLB-E22")
    return p[p.split == split].event_id.tolist()


def prep_tabs():
    P = GP.Prep()
    P.lineups()
    P._team_index()
    P.bullpen_cumulative()
    for split in ("val", "test"):
        f = OUT4 / f"games_{split}.npz"
        if f.exists():
            continue
        have = set(P.gl.gid)
        gids = [g for g in eval_gids(split) if g in have]
        log(split, "games", len(gids), "of", len(eval_gids(split)))
        out = P.build(np.array(gids))
        np.savez_compressed(f, **out)
    log("tabs done")


def load_tab(split):
    z = np.load(OUT4 / f"games_{split}.npz", allow_pickle=True)
    return {k: z[k] for k in z.files}


def run(split, name, ver, sp_known, N, u, sig, seed, tab, eng):
    f = OUT4 / f"sim_{split}_{name}_N{N}_u{u}_s{sig}.npz"
    if f.exists():
        return
    t = time.time()
    res = eng.simulate(tab, ver, sp_known, N, seed, u_scale=u, sig_g=sig)
    np.savez_compressed(f, **res)
    log("saved", f.name, round(time.time() - t), "s")


def main():
    stage = sys.argv[1]
    if stage == "prep":
        return prep_tabs()
    eng = Engine()
    if stage == "select":
        tab = load_tab("val")
        for u, s in SELECT_GRID:
            run("val", "S_only", *VARIANTS["S_only"], N_SELECT, u, s, 101, tab, eng)
    elif stage in ("val", "test"):
        cfg = json.load(open(OUT4 / "config.json"))
        tab = load_tab(stage)
        for name, (ver, known) in VARIANTS.items():
            N = N_VAL if stage == "val" else N_TEST[name]
            run(stage, name, ver, known, N, cfg["u"], cfg["sigma_g"], 202 if stage == "val" else 303, tab, eng)


if __name__ == "__main__":
    main()
