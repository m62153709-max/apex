"""Tune state models on validation years only and cache the pre-match feature table.

Run: uv run python -m labs.tennis.pipeline
"""
import json
import pickle

from apex import PROCESSED
from labs.tennis import common as C

DIR = PROCESSED / "tennis"


def main():
    DIR.mkdir(parents=True, exist_ok=True)
    for tour in ("atp", "wta"):
        d = C.load(tour)
        elo_p, sr_p = C.tune_elo(d), C.tune_serve(d)
        table, state = C.build(d, elo_p, sr_p)
        table.to_parquet(DIR / f"{tour}_features.parquet", index=False)
        (DIR / f"{tour}_params.json").write_text(json.dumps({"elo": elo_p, "serve_return": sr_p}, indent=1))
        sr = state["sr"]
        snapshot = {"sr_state": sr.state, "mu": sr.mu, "players": state["players"],
                    "elo": dict(state["elo"].r),
                    "surface_elo": {k: dict(v.r) for k, v in state["surface"].items()},
                    "half_life": sr.hl}
        with open(DIR / f"{tour}_state.pkl", "wb") as f:
            pickle.dump(snapshot, f)
        print(tour, len(table), elo_p, sr_p, table["season"].map(C.split_of).value_counts().to_dict())


if __name__ == "__main__":
    main()
