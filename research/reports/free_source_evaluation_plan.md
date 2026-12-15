# Free permitted sources: controlled evaluation plan (2026-12-15)

No spend, no X, no scraping beyond what `data_source_review.md` already covers. Nothing here was executed; no metric exists.
Baselines: BB-E09 (Phase II xgboost play model, log loss 0.2176) and BB-E19 (Phase III tuned model with EB/workload features,
0.2047, Preliminary; absence-aware logistic 0.2819) for NBA; the existing NFL injury/availability models (football lab, to be named from its
hypotheses file at pre-registration time). Gates and statistics follow `intel_phase3_prereg.md` (INT-E10/E11). Not betting advice.

## 1. Sources
| Source | What is timestamped | Permission status | Point-in-time discipline |
|---|---|---|---|
| NBA official injury report PDF (`ak-static.cms.nba.com`), already collected about 6 times daily | Report issue time in the PDF plus our `retrieved_at` | Probably within terms for private research; ambiguous (database clause); no joining to odds, no publication of tables | Use only snapshots with `retrieved_at` < cutoff; one status per player-event per cutoff = last snapshot before it |
| NBA daily lineups (Expected/Confirmed) | `retrieved_at` only | Last fetch returned 404 (closed door; do not retry harder) | Same; E10 gate needs >= 100 Confirmed team-games and none exist yet |
| nflverse injuries (CC BY 4.0) | Weekly report with `date_modified`; practice-status days | Licence clear; upstream terms unverified | Use `date_modified` as publish time, `retrieved_at` as archive time; larger of the two |
| Official team announcements via permitted public feeds | Feed item `pubDate` plus `retrieved_at` | UNRESOLVED per team: needs each team's RSS/terms read; none collected yet | Only feeds whose terms allow automated reading; drop items with `pubDate` > `retrieved_at` or unparsable |
| Bluesky public AppView (open API), archives under `data/raw/nba/intel_p3/` (4 probe files, 2026-12-15) | `createdAt` per post; `retrieved_at` | Open unauthenticated API; per-account verification still required (bots and mirrors exist) | Posts usable only if `createdAt` < cutoff and `retrieved_at` < the analysis date used for scoring; note edit/deletion survivorship |
ESPN injuries/depth/transactions: paused-by-recommendation pending founder reply (data_source_review.md); not a basis for new evaluations.

## 2. Evaluation design at fixed horizons
- Unit: NBA Q/D player-game (participation), NFL listed-player-game (Questionable/Doubtful/Out on Friday report; QB starter change as exploratory).
- Horizons: T-3h (primary information set), T-90min (primary evaluation), T-30min and T-6h (secondary). At each horizon every
  feature is built only from rows with `retrieved_at` <= T-h; rows after are invisible. Features are snapshotted in a
  frozen table (`data/processed/intelligence_p3/pit_<horizon>.parquet`) with the cutoff written into each row.
- Baselines retuned as hard as the challenger on the same validation rows (Phase III rule): (a) latest-official-status lookup at the horizon,
  (b) BB-E09, (c) BB-E19 where its features exist at that horizon. NFL: the football lab's injury model at the same horizon.
- Challenger: logit p = logit p_base + sum_k beta_k z_k, K <= 5 frozen indicators (late downgrade/upgrade, lineup Expected-to-Confirmed,
  official team post says out/in/limited, reporter claim; per source family). Ridge N(0,1) prior, MAP, one fit on the first 60% of dates
  chronologically, one evaluation on the last 40%. Metric: participation log loss; date-clustered bootstrap (1,000 reps), min effect -0.01.
- Placebo: shift information 24h earlier; permutation of z within date. Both must give ~0.
- Status: Preliminary only if CI < 0 and effect >= min; Rejected if point estimate >= 0; else Inconclusive. Auditor only validates.

## 3. Sample-size gates (before any metric is computed)
Run a family only when: NBA >= 1,000 Q/D player-games with true `retrieved_at` at two horizons and >= 100 Confirmed-lineup team-games
(about mid-March 2027); Bluesky/team-post family >= 700 player-games with a relevant verified post (30% coverage implies about 2,300 Q/D rows,
per proposal section 5); NFL: report that about 270 games per season gives too few QB-change events (expect < 40 per season), so NFL is
exploratory and unpowered until >= 2 seasons of weekly archives exist (nflverse history is available, so the NFL official-report
horizon test can use past seasons, but only with `date_modified` as time and no retroactive retuning of the baseline). A gate failure means "not yet run", recorded in STATE.md.
Current archive: 129 player-events, 20 ever Q/D, 2 status changes: far below every gate.

## 4. Multiple testing
Primary family = {INT-E10 official/lineup, INT-E11 posts}; Holm at 0.05 across these two. Horizons T-30min, T-6h and conditional minutes
CRPS are secondaries (Holm over the 3, reported not decisive). NFL is exploratory with no inference claim. Every configuration
examined increments `n_variants_tried` in the hypotheses file; account lists, regexes and indicators are frozen and hashed before the
first test row is scored. Multiple Bluesky accounts are one family, not tested individually (walk-forward Beta-smoothed credibility instead).

## 5. Archival collector extension (PROPOSAL; `prospective.py` and the ledger untouched)
Gaps: (1) no post archive; (2) no per-item publish time stored separately from `retrieved_at` for feeds; (3) lineups 404 handled as a closed door only by convention.
Proposed new module `labs/intelligence/phase3/posts_collector.py` (separate from `prospective.py`), run on the same cadence:
```
ACCOUNTS = json (accounts_v1.json): [{handle, did, team, role, verified_by_url}]   # verified by linkage from outlet page
for a in ACCOUNTS:
    url = f"https://public.api.bsky.app/xrpc/app.bsky.feed.getAuthorFeed?actor={a.did}&limit=100&filter=posts_no_replies"
    rel = f"intel_p3/bsky_{a.handle}_{utc:%Y%m%dT%H%M}.json"      # new dated name, immutable raw file
    fetch(url, rel, "nba", "bluesky public AppView", "AT Protocol open API; private research", pause=1.0)
    rows += [{post_uri, created_at, retrieved_at, handle, text_sha256, is_repost, text}]  # engagement dropped
append to data/processed/pregame/posts.jsonl (append-only), plus keyword flag via frozen regex
```
Minimal patch to `prospective.py` (for the director to apply, if wanted): add `posts_collector.snapshot()` to the end of `snapshot()` behind a try/except
so a failure never blocks the main collector, and a `"posts"` entry in `collector_log.jsonl`. Rules: at most 40 accounts x 1 request per snapshot, 1 s pause,
honest UA `apex-research/0.1`, stop on 4xx/429 for that run, no login, no scraping of any site. Feed items from teams are added only after each team's terms are read and logged in `data_source_review.md`.
Two clocks per row (`published_at`, `retrieved_at`); the collector never backfills `retrieved_at`.

## 6. Unresolved source permissions and alternatives
| Item | Unresolved | Alternative meanwhile |
|---|---|---|
| X (any route, incl. Monid scrapers) | Founder has not authorised; ToS bar scraping | Bluesky + official feeds; official paid X API only if separately funded and approved |
| NBA.com injury PDF and lineups | Database/"statistics" clause ambiguity; written permission not yet requested; lineups 404 | Keep archive private, never join to odds; injury PDF only; ask NBA for permission if founder authorises |
| ESPN site.api (injuries/depth/transactions) | Disney terms read as barring automated extraction | nflverse injuries/depth for NFL; sportsdataverse mirrors for NBA history; pause those collectors |
| Team RSS/news feeds | Terms unread, handles/feeds unselected | Read terms per team first; start with 3 teams with clear feed terms |
| Bluesky accounts | No verified list; most NBA beat reporters likely X-only | Pilot 0: verify accounts by outlet-page linkage, measure coverage before any claim |
| nflverse upstream | Upstream NFL terms not stated | Use for private research, CC BY 4.0 attribution |
| Monid terms page | 404; unknown warranty on provider legality | Do not rely on Monid for restricted sources |
