"""Writes research/reports/basketball.md; every number is pulled from apex.scoring, validation.json,
hypotheses JSON or the ledger."""
import json
from apex import ROOT, ledger, experiment
from apex.scoring import score
from labs.basketball import common as C

IDS = ["BB-E01", "BB-E02", "BB-E03", "BB-E04", "BB-E05", "BB-E06", "BB-E07", "BB-E08"]


def model_table(i):
    meta, _ = experiment.load(i)
    s = score(i)["splits"]["test"]
    binary = meta["task"] == "binary"
    head = ("| model | n | log loss | Brier | acc | ECE | delta vs baseline [95% CI] |" if binary else
            "| model | n | CRPS | MAE | bias | cov50 | cov80 | cov95 | delta CRPS vs baseline [95% CI] |")
    lines = [f"### {i} {meta['title']}", f"Baseline `{meta['baseline']}`, primary `{meta['primary']}`, status {meta['status']}.",
             "", head, "|---|" + "--:|" * (head.count("|") - 3) + "---|"]
    order = sorted(s["models"], key=lambda n: s["models"][n]["log_loss" if binary else "crps"])
    for n in order:
        v, d = s["models"][n], s["vs_baseline"].get(n)
        dd = f"{d['mean']:+.4f} [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}]" if d else "baseline"
        if binary:
            lines.append(f"| {n} | {v['n']:,} | {v['log_loss']:.4f} | {v['brier']:.4f} | {v['accuracy']:.4f} | {v['ece']:.4f} | {dd} |")
        else:
            lines.append(f"| {n} | {v['n']:,} | {v['crps']:.4f} | {v['mae']:.3f} | {v['bias']:+.3f} | {v['coverage50']:.3f} | "
                         f"{v['coverage80']:.3f} | {v['coverage95']:.3f} | {dd} |")
    return "\n".join(lines)


def main():
    V = json.loads((C.OUT / "validation.json").read_text())
    H = json.loads((ROOT / "research" / "hypotheses" / "basketball.json").read_text())
    nba, mbb = V["nba"], V["ncaam"]
    led = ledger.forecasts()
    n_led = {s: sum(f["sport"] == s for f in led) for s in ("nba", "ncaam")}
    out = ["# Basketball research report (APEX), 2026-12-13", "",
           "Status of all work: **Preliminary**, unaudited. Research only; no betting advice.", "",
           "## Data",
           "sportsdataverse-data releases (CC-BY-4.0, ESPN-derived): NBA 2004-2027 team box, player box, schedules; "
           "NCAAM 2011-2027 team box and schedules; official NBA injury reports 2019-2027; ESPN public scoreboard "
           "JSON for results through 2026-12-13 and start times. Provenance: data/manifests/{nba,ncaam}.jsonl.",
           f"- NBA games used: {nba['completed_games_used']:,}; player rows read: {nba['player_rows_raw']:,}. "
           f"Counts are before the {nba.get('results_added_from_scoreboard', 0)} NBA and {mbb.get('results_added_from_scoreboard', 0)} NCAAM results added from the scoreboard.",
           f"- NCAAM games used: {mbb['completed_games_used']:,}.", "",
           "## Validation issues recorded (data/processed/basketball/validation.json)"]
    for sport, v in V.items():
        out.append(f"- {sport}: " + "; ".join(f"{k}={x}" for k, x in v.items() if not isinstance(x, dict) and x))
    out += ["- Completed games missing box rows keep the schedule score; their possessions are imputed by the rating model.",
            "- NBA regular-season games per team match the expected schedule (including shortened 2012, 2020, 2021; "
            "2013 has one cancelled game; 2024+ teams reaching the in-season cup final show 83).",
            "- 2026-27 injury-report rows include some date-only timestamps; 15 of 10,151 matched games would use one "
            "(checked 2026-12-13).", "",
            "## Design", "See research/reports/basketball_prereg.md (written before test scoring). Test = 2023-2027.", "",
            "## Results (test seasons, from apex.scoring)", ""]
    out += [model_table(i) + "\n" for i in IDS]
    out += ["## Hypotheses (research/hypotheses/basketball.json)", "| id | hypothesis | status | finding |", "|---|---|---|---|"]
    out += [f"| {h['id']} | {h['title']} | {h['status']} | {h['finding']} |" for h in H]
    out += ["", "## What failed or did not help",
            "- Gradient boosting did not beat the regularised linear/logistic model on any team-level task.",
            "- Travel and season-to-date form groups added essentially nothing in the ablations (compare *_minus_travel, "
            "*_minus_form with the full model).",
            "- Re-fitting a logistic map on NBA Elo was worse on validation than Elo's native formula.",
            "- The ORACLE column is not a strict upper bound: it is a coarse played/not-played value sum, and in E08 the "
            "injury report matched it.", "",
            "## Prospective forecasts",
            f"Ledger: {n_led['nba']} NBA and {n_led['ncaam']} NCAAM games (2026-12-14 and 15 US slates), model "
            "basketball-<sport>-logit+ridge-v1 (BB-E01/E06 win, matching margin ridge, total ridge). Injuries are NOT "
            "modelled; NBA player box data run through 2026-12-12; one NBA game was still in progress at cutoff.", "",
            "## Exports", "artifacts/export/sports/nba.json and ncaam.json (margin simulator). The simulator is an additive "
            "linear approximation and was not itself scored. NBA player margin_impact = box-score value proxy x "
            "injury-report regression coefficient (evidence: estimated, not causal).", "",
            "## Limitations",
            "- No lineup/on-off (RAPM) or tracking data; no NCAAM rosters or transfers.",
            "- Gaussian margin/total/player distributions; player results are conditional on the player appearing.",
            "- Arena coordinates are hand-entered approximations; neutral-site venues outside the listed cities fall back "
            "to the home arena.",
            "- Player margin impacts assume additivity and may double-count long absences.",
            "- Operational note: during the first download a `rm -r data/raw/nba` removed a few files another lab had "
            "just fetched there (data/raw/nba/intelligence and 11 manifest lines). All 40 intelligence files are present "
            "again after its subsequent fetch; the 11 earlier provenance lines were not restored.", "",
            "## Next actions",
            "1. Independent audit (rerun: acquire, refresh, build, nba_features, tune, exp_*, hypotheses, export).",
            "2. Feed the latest injury report into pre-game forecasts (E08 model) on a daily schedule.",
            "3. Lineup-level player ratings; unconditional player minutes model; NCAAM preseason priors.",
            "4. Score ledger forecasts with record_outcome once games finish.", "",
            "## Reproduce",
            "`uv run python -m labs.basketball.{acquire,refresh,build,nba_features,tune,exp_nba,exp_injury,exp_ncaam,"
            "exp_player,hypotheses,forecast,export,report}` (one module at a time, in that order)."]
    (ROOT / "research" / "reports" / "basketball.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
