"""Write FROZEN_*.md hash listings with apex.freeze (git independent).
uv run python -m labs.football.phase4.player.freeze_specs info|keynum|prod"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from apex import ROOT, freeze
from labs.football.phase4.player import common4 as C

H = ROOT / "labs" / "football" / "phase4" / "player"
P4 = "labs/football/phase4/player/"
SPECS = {
    "info": dict(
        spec_id="nfl-p4-info-opp", model_version="nfl-p4-ctxbase-1 (research only, not in the ledger)",
        code=[P4 + f for f in ("common4.py", "ctxbase.py", "oppadj.py", "oppstate.py", "variants.py", "run_info.py")] +
             ["labs/football/phase3/workload/" + f for f in ("model.py", "baseline.py", "common.py", "data.py", "run.py")],
        cfg=["data/processed/football_p4/ctx_config.json", "data/processed/football_p4/opp_config.json", "data/processed/football_p4/opp_ref.json",
             "data/processed/football_p3/workload/baseline_config.json"],
        manifest=("nfl", ("stats_player_week_", "snap_counts_", "injuries_", "play_by_play_", "players.parquet", "games.csv")),
        text="Context-aware equally tuned baseline (E42-E49) and opponent-adjusted variants (E50); challenger = frozen Phase III structural simulator "
             "(sim_final_*). Training 2013..season-1, selection 2018-2021 only, test 2022-2026 (L0, seen). Primary metric quantile CRPS (conditional on playing). "
             "Baselines: Phase III tuned baseline AND ctx baseline (strongest simple model), both frozen. Minimum effects 1% (E42-E48, E49-E?) and 0.5% (opponent)."),
    "keynum": dict(
        spec_id="nfl-p4-keynum", model_version="nfl-p4-keynum-1 (research only)",
        code=[P4 + f for f in ("keynum.py", "common4.py")] + ["labs/football/phase3/team/" + f for f in
              ("build.py", "common3.py", "evalcore.py", "discrete.py", "ssm.py", "fit.py", "data.py", "qbcand.py")],
        cfg=["data/processed/football_p4/keynum_ratio.json", "data/processed/football_p3/theta_noqb_2017.json"],
        manifest=("nfl", ("games.csv",)),
        text="Key-number pmf reweight fitted on 2008-2017 predictions of the QB-less filter (E36 recipe), frozen; one look on 2000-2002; comparators discretised Gaussian, "
             "Skellam, five-key model. Primary: log score, minimum -0.02."),
    "dep": dict(
        spec_id="nfl-p4-dep-l1", model_version="nfl-p4-dep-1 (research only)",
        code=[P4 + f for f in ("l1_dep.py", "depcore.py", "dependence.py", "dep_sim.py", "common4.py")],
        cfg=["data/processed/football_p4/l1_dep_params.json"],
        manifest=("nfl", ("stats_player_week_",)),
        text="Copula / mixture parameters per pair type fitted on 2012-2017 PIT cells (marginals expanding-window empirical bins on EW means); one look at 2008-2011 box scores. "
             "Candidates independence, Gaussian copula, 2-component mixture; metric 16-cell PIT log score and energy score; minimum 0.005."),
    "prod": dict(
        spec_id="nfl-v2.0-production", model_version="nfl-v2.0 (hash only; spec unchanged)",
        code=["labs/football/" + f for f in ("prospective.py", "games.py", "features.py", "forecast.py", "players.py")] +
             ["labs/football/phase2/" + f for f in ("forecast_players.py", "players.py", "table.py", "common.py", "games.py")],
        cfg=["labs/football/config.json", "labs/football/phase2/players_config.json", "labs/football/phase2/games_config.json", "labs/football/discrete_margin.json"],
        manifest=("nfl", ("stats_player_week_", "snap_counts_", "injuries_", "play_by_play_", "players.parquet", "games.csv")),
        text="Production nfl-v2.0: game p_home = logit_full (NFL-E02), margin and total = ridge (NFL-E05/E06), players = Phase II primaries (NFL-E12..E20), as wired in "
             "labs/football/prospective.py. Identified from the plugin imports; files that exist only in the legacy forecast.py path are listed as well."),
}


def manifest_lines(sport, keys):
    out = []
    for ln in (ROOT / "data" / "manifests" / f"{sport}.jsonl").read_text().splitlines():
        j = json.loads(ln)
        p = j.get("path", "")
        if "/p4/" in p or "/refresh/" in p:
            continue
        if any(k in p for k in keys):
            out.append(ln)
    return out


def main(name):
    s = SPECS[name]
    d = H / "frozen" / name
    d.mkdir(parents=True, exist_ok=True)
    lines = manifest_lines(*s["manifest"])
    (d / "manifest_lines.jsonl").write_text("\n".join(lines) + "\n")
    files = [ROOT / f for f in s["code"] + s["cfg"] if (ROOT / f).exists()]
    missing = [f for f in s["code"] + s["cfg"] if not (ROOT / f).exists()]
    files.append(d / "manifest_lines.jsonl")
    if name == "keynum":
        files.append(ROOT / "data/processed/football_p3/run_noqb_2017_oracle.pkl")
    r = freeze.freeze(d, files)
    md = [f"# FROZEN {s['spec_id']}", "", f"- spec_id: {s['spec_id']}", f"- model_version: {s['model_version']}",
          f"- frozen_at_utc: {r['frozen_at_utc']}", f"- **spec hash (sha256 of sorted path:sha256 listing): `{r['spec_hash']}`**",
          f"- manifest lines hashed: {len(lines)} (data/manifests/{s['manifest'][0]}.jsonl, training-source entries, listing in frozen/{name}/manifest_lines.jsonl)",
          f"- description: {s['text']}", f"- missing (not hashed): {missing}", "", "## File hashes", ""]
    md += [f"- `{Path(k).relative_to(ROOT) if k.startswith(str(ROOT)) else k}` {v}" for k, v in sorted(r["files"].items())]
    (H / f"FROZEN_{name}.md").write_text("\n".join(md) + "\n")
    print(name, r["spec_hash"], len(files), "files", missing)


if __name__ == "__main__":
    main(sys.argv[1])
