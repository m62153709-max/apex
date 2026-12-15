"""Cross-check the TennisMyLife files against the independent-lineage Sackmann mirror.

Run: uv run python -m labs.tennis.integrity
"""
import json

import pandas as pd

from apex import RAW, ROOT
from labs.tennis.common import norm

T = RAW / "tennis"


def compare(tour, year):
    a = pd.read_csv(T / "tmlweb" / f"{tour}_{year}.csv", low_memory=False)
    b = pd.read_csv(T / "mirror" / f"{tour}_matches_{year}.csv", low_memory=False)
    for d in (a, b):
        d["k"] = (d.tourney_date.astype(str).str[:6] + "|" + d.winner_name.map(norm) + "|"
                  + d.loser_name.map(norm))
    a, b = a.drop_duplicates("k"), b.drop_duplicates("k")
    m = a.merge(b, on="k", suffixes=("", "_m"))
    stats = m[m.w_svpt.notna() & m.w_svpt_m.notna()]
    return {"tour": tour, "year": year, "tml_rows": len(a), "mirror_rows": len(b), "matched": len(m),
            "score_agreement": round(float((m.score.str.strip() == m.score_m.str.strip()).mean()), 4),
            "serve_points_agreement": round(float((stats.w_svpt == stats.w_svpt_m).mean()), 4)}


def main():
    out = [compare(t, y) for t in ("atp", "wta") for y in range(2000, 2027)]
    (ROOT / "labs" / "tennis" / "results_integrity.json").write_text(json.dumps(out, indent=1))
    d = pd.DataFrame(out)
    print(d.groupby("tour")[["score_agreement", "serve_points_agreement"]].agg(["min", "median"]).to_string())
    print(d[d.serve_points_agreement < 0.95][["tour", "year", "serve_points_agreement"]].to_string(index=False))
    print(d[d.year >= 2024].to_string(index=False))


if __name__ == "__main__":
    main()
