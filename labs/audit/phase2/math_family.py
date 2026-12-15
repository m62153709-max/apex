"""Multiplicity correction for MATH-E01..E24: within the 24, and over all 62 Phase I primary tests (38 + 24).
Also re-applies the pre-registered decision rule and checks authors' statuses.

`uv run python -m labs.audit.phase2.math_family`
"""
import json
from pathlib import Path
from labs.audit import family as F

MATH = {f"MATH-E{i:02d}": .002 for i in range(1, 25)}
MATH.update({"MATH-E17": .05, "MATH-E19": .05, "MATH-E20": .05, "MATH-E21": .05, "MATH-E24": .005})


def rule(r, m):
    if r["hi"] < 0 and -r["mean"] >= m:
        return "Preliminary"
    if r["mean"] >= 0 or r["lo"] > -m:
        return "Rejected"
    return "Inconclusive"


def main():
    old = list(F.MIN)
    F.MIN.update(MATH)
    res = {i: F.one(i) for i in [*old, *MATH]}
    out = {}
    for name, ids in (("math24", list(MATH)), ("all62", [*old, *MATH])):
        for key, field in (("p", "p_holm"), ("p_week", "p_holm_week")):
            holm, bh = F.adjust([res[i][key] for i in ids])
            for i, h, q in zip(ids, holm, bh):
                out.setdefault(i, {})[f"{field}_{name}"] = float(h)
                if key == "p":
                    out[i][f"q_bh_{name}"] = float(q)
    for i in out:
        out[i].update({k: res[i][k] for k in ("mean", "lo", "hi", "p", "p_week", "by_season", "seasons_better",
                                               "seasons", "min_effect", "meets_min", "n")})
        if i in MATH:
            author = json.loads(Path(f"research/experiments/{i}.json").read_text())["status"]
            out[i]["rule_status"], out[i]["author_status"] = rule(res[i], MATH[i]), author
    Path("labs/audit/phase2/math_family.json").write_text(json.dumps(out, indent=1))
    for i in MATH:
        r = out[i]
        print(f"{i} d={r['mean']:+.5f} [{r['lo']:+.5f},{r['hi']:+.5f}] p={r['p']:.1e} holm24={r['p_holm_math24']:.1e} "
              f"holm62={r['p_holm_all62']:.1e} holmw62={r['p_holm_week_all62']:.1e} seasons={r['seasons_better']}/{r['seasons']} "
              f"author={r['author_status']} rule={r['rule_status']}")
    print("Previously audited experiments whose Holm status changes when the family grows 38 -> 62:")
    old_res = json.loads(Path("labs/audit/family.json").read_text())
    for i in old:
        a, b = old_res[i]["p_holm"], out[i]["p_holm_all62"]
        verdict = json.loads(Path(f"research/audits/{i}.json").read_text())["status"]
        if (a < .05) != (b < .05) or (verdict == "Validated" and (b >= .05 or out[i]["p_holm_week_all62"] >= .05)):
            print(f"  {i} {verdict} holm38={a:.3g} holm62={b:.3g} week62={out[i]['p_holm_week_all62']:.3g}")


if __name__ == "__main__":
    main()
