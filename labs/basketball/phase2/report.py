"""Write research/reports/basketball_phase2.md; every number comes from apex.scoring or saved hypothesis findings."""
import json

from apex import ROOT, experiment, scoring

IDS = [f"BB-E{i:02d}" for i in range(9, 19)]


def table():
    out = ["| id | target | n test | loss | baseline | primary | delta [95% CI] | author status |", "|---|---|---|---|---|---|---|---|"]
    for i in IDS:
        meta, _ = experiment.load(i)
        s = scoring.score(i)["splits"]["test"]
        m, b, p = s["loss_metric"], meta["baseline"], meta["primary"]
        c = s["vs_baseline"][p]
        out.append(f"| {i} | {meta['title']} | {s['models'][p]['n']} | {m} | {s['models'][b][m]:.5f} | "
                   f"{s['models'][p][m]:.5f} | {c['mean']:+.5f} [{c['ci95'][0]:+.5f}, {c['ci95'][1]:+.5f}] | {meta['status']} |")
    return "\n".join(out)


def secondary():
    out = []
    for i in IDS:
        meta, _ = experiment.load(i)
        r = scoring.score(i)["splits"]
        m = r["test"]["loss_metric"]
        out.append(f"- {i} (validation / test {m}): " + "; ".join(
            f"{n} {r['val']['models'][n][m]:.5f} / {v[m]:.5f}" for n, v in r["test"]["models"].items()))
    return "\n".join(out)


def main():
    hyps = [h for h in json.loads((ROOT / "research/hypotheses/basketball.json").read_text())
            if int(h["id"].split("H")[1]) >= 17]
    text = f"""# Basketball Phase II

Pre-registration: `research/reports/basketball_phase2_prereg.md`. Numbers below are recomputed by `apex.scoring`
and are unaudited. Test seasons 2025-2027 were already scored in Phase I, so they are not fresh; only the prospective
ledger is clean. Player scores are unconditional (did-not-play counts as 0) and share one participation model.

## Test results (primary minus baseline; negative is better)
{table()}

## All models
{secondary()}

## Hypotheses
""" + "\n".join(f"- {h['id']} ({h['status']}): {h['title']}. {h['finding'] if h['id'] in ('BB-H17', 'BB-H21', 'BB-H22') else ''}"
                for h in hyps) + """

BB-H17, H21 and H22 come from an exploratory residual analysis (`phase2/absence.py`) that was not pre-registered; the
thresholds are the author's.

## Reading
- Player models: boosted minutes with availability times boosted rates cleared the pre-registered minimum for
  participation, points, rebounds, assists, 3PM, 3PA and minutes. Removing injury and teammate availability gives back a
  large part of the gain (see boost_no_absence above).
- Joint points+rebounds+assists: shared minutes and a game factor beat independence, but by less than the minimum
  (Inconclusive). On validation the simpler direct total was best and is what the plugin uses.
- Team models: roster-aware strength improves on both the tuned team baseline and the simple injury adjustment
  (BB-E17/E18). Smaller gains remain at the 6h and 24h information cutoffs.
- Interval coverage for count and minutes forecasts is above nominal on the test block; the unconditional targets have a
  large atom at zero and discrete support, so coverage was not calibrated further.

## Prospective use (`labs/basketball/prospective.py`)
- NBA `nba-v2.1`: games from BB-E17 (p_home) and BB-E18 (margin), totals from BB-E03; players from the
  validation-selected models of BB-E09..E16. Records made under `nba-v2.0` (simpler player models, BB-E08 games) stay
  in the ledger and are a different model.
- NCAAM `ncaam-v2.0`: unchanged.
- Tested with `apex.daily.run_plugin` for forecasts and player outcomes; the ledger was not written.

## Amendments
A player appearing twice in one game after a trade is kept once (report-listed row); see the prereg amendment, made
before any test metric was computed.

## Not completed
- No Phase II NCAAM research (no new features, player models or injury information).
- No lineup or on-off (RAPM) data; impact values are box-score and with-or-without based, not causal.
- No confirmed starting lineups or minute restrictions; no prospective scoring of Phase II yet.
- No independent audit. The NBA simulator export does not use the roster-aware model.
- The pre-registered secondary "rows where the player appeared" was not tabulated separately (the group__appeared column
  is saved in the predictions for the auditor).

## Reproduce
`uv run python -m labs.basketball.phase2.<m>` for m in research, exp_player, choose, exp_team, absence, hypotheses,
export, report. exp_player checkpoints per season under `data/processed/basketball/phase2/season_tables_*.pkl`; research
deletes them, so the full sequence refits (about 90 minutes on this shared machine).
"""
    (ROOT / "research/reports/basketball_phase2.md").write_text(text)
    print(table())


if __name__ == "__main__":
    main()
