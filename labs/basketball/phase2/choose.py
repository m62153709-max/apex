"""Pre-registered operational selection: per target, the model with the lowest VALIDATION loss (BB-E09..E16).
The no-absence ablation is not a candidate."""
import json

from apex import scoring
from labs.basketball.phase2.data import OUT, STATS

IDS = {"p_play": "BB-E09", "pts": "BB-E10", "reb": "BB-E11", "ast": "BB-E12", "fg3m": "BB-E13", "fg3a": "BB-E14",
       "min": "BB-E15", "pra": "BB-E16"}


def best(exp_id):
    s = scoring.score(exp_id)["splits"]["val"]
    return min((m for m in s["models"] if m != "boost_no_absence"), key=lambda m: s["models"][m][s["loss_metric"]])


def main():
    c = {t: best(e) for t, e in IDS.items()}
    out = {"stats": {s: c[s] for s in STATS}, "min": c["min"], "pra": c["pra"], "p_play": c["p_play"]}
    (OUT / "player_choice.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    main()
