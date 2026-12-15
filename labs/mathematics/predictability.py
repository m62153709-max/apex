"""Cross-sport skill table from apex.scoring outputs -> artifacts/export/predictability.json."""
import json

import numpy as np

from apex import EXPORT, experiment
from apex.scoring import score

# sport, binary experiment, naive column (None = coin flip), rating column, continuous experiment, naive column
WIN = [("NBA", "BB-E01", "home_rate", "elo_mov", "BB-E02", "const_home", "home margin"),
       ("NCAAM", "BB-E06", "home_rate", "elo_mov", "BB-E07", "const_home", "home margin"),
       ("NFL", "NFL-E01", "home_rate", "elo", "NFL-E05", "constant", "home margin"),
       ("MLB", "MLB-E01", "home_rate", "elo", "MLB-E02", "league_nb", "team runs"),
       ("ATP", "TEN-E01", None, "elo", "TEN-E05", "empirical", "total games"),
       ("WTA", "TEN-E02", None, "elo", "TEN-E06", "empirical", "total games")]
PRIMARY_FROM = {"NFL": "NFL-E02"}


def main():
    rows = []
    for sport, eid, naive, rating, ceid, cnaive, target in WIN:
        pid = PRIMARY_FROM.get(sport, eid)
        sc, psc = score(eid)["splits"]["test"], score(pid)["splits"]["test"]
        prim = experiment.load(pid)[0]["primary"]
        _, d = experiment.load(eid)
        d = d[d.split == "test"]
        p = psc["models"][prim]
        n_ll = sc["models"][naive]["log_loss"] if naive else float(np.log(2))
        n_br = sc["models"][naive]["brier"] if naive else 0.25
        c = score(ceid)["splits"]["test"]["models"]
        cprim = experiment.load(ceid)[0]["primary"]
        rows.append({
            "sport": sport, "source_experiment": pid, "n": p["n"], "test_seasons": sorted(int(s) for s in d.season.unique()),
            "naive": naive or "coin flip (orientation is arbitrary)", "naive_log_loss": n_ll,
            "model": prim, "model_log_loss": p["log_loss"], "model_brier": p["brier"], "accuracy": p["accuracy"],
            "log_loss_skill": 1 - p["log_loss"] / n_ll, "brier_skill": 1 - p["brier"] / n_br,
            "rating_only": rating, "rating_log_loss_skill": 1 - sc["models"][rating]["log_loss"] / n_ll,
            "score_target": target, "score_experiment": ceid, "score_naive": cnaive, "score_model": cprim,
            "score_naive_crps": c[cnaive]["crps"], "score_model_crps": c[cprim]["crps"],
            "score_crps_skill": 1 - c[cprim]["crps"] / c[cnaive]["crps"]})
    rows.sort(key=lambda r: -r["log_loss_skill"])
    caveats = [
        "Skill is relative to a different naive baseline in each sport (home rate, or coin flip for tennis).",
        "Test windows, sample sizes and model effort differ by sport; skill reflects the models built here, not a limit.",
        "Schedule mix matters: tennis draws and college schedules include many mismatches, which raises skill.",
        "Game-level units differ (one tennis match, one of 17 NFL games, one of 162 MLB games).",
        "Score-CRPS skill compares different quantities (margin, team runs, total games) and is not comparable to win skill.",
        "No confidence intervals on the skill scores; unaudited source experiments."]
    (EXPORT / "predictability.json").write_text(json.dumps(
        {"generated_by": "uv run python -m labs.mathematics.predictability", "rows": rows, "caveats": caveats}, indent=1))
    for r in rows:
        print(f"{r['sport']:6} {r['n']:6} LL skill {r['log_loss_skill']:.4f} brier {r['brier_skill']:.4f} "
              f"rating {r['rating_log_loss_skill']:.4f} score {r['score_crps_skill']:.4f} acc {r['accuracy']:.3f}")


if __name__ == "__main__":
    main()
