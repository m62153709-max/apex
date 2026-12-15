# Runbook: Monid Pilot 1 (X coverage, cap $0.25), prepared 2026-12-15

Status: PREPARED, NEVER RUN. No Monid endpoint was executed, no top-up, no promo. Script:
`labs/intelligence/phase3/pilot_monid.py`; guard tests: `tests/test_monid_pilot_guard.py` (8 pass, no network).
Not betting advice; no odds are used. X remains EXCLUDED until the founder says otherwise: both endpoints scrape X, and X's
terms bar scraping without consent (see `monid_reporter_proposal.md` section 3). Recommended default: do not run; use
the free route in `free_source_evaluation_plan.md`.

## 1. Before authorising (all free)
1. Decide the X terms question (proposal "Founder decision 1"). If refused, stop here.
2. Re-inspect both endpoints with `monid inspect` (free) and confirm: price still equals the table in the script
   (`ENDPOINTS`), the provider/endpoint slugs, and whether the input accepts `max_cost_usd`. Edit `ENDPOINTS` if prices moved;
   if any price is more than 2x the inspected value, do not run. Check `monid balance` is at least $0.25 (was $1.00).
3. Freeze inputs: `labs/intelligence/phase3/accounts_v1.json` (about 90 handles chosen by role, before outcomes) and
   `labs/intelligence/phase3/pilot_windows_v1.json`: 100 team-game windows, list of `{event, query, since_time, until_time}`
   sampled by date with a recorded seed from 2025-26 Q/D team-games (not by outcome or by post availability). Record the sha256 of both
   files in `labs/intelligence/phase3/STATE.md`. Pilot B account/date probes in the script are placeholders until the
   accounts file exists; replace them before running.
4. Dry run: `uv run python -m labs.intelligence.phase3.pilot_monid`. Check the printed endpoints, inputs, per-call
   `max_cost_usd`, worst case ($0.197 for 260 calls, 2x price per call) and the cap ($0.25).

## 2. Authorise and run (founder only)
```
export APEX_MONID_PILOT_AUTHORIZED=yes-spend-up-to-0.25-usd
export APEX_MONID_X_TERMS_ACCEPTED=yes-founder-accepts-x-terms-risk
uv run python -m labs.intelligence.phase3.pilot_monid --execute
```
All three conditions (two variables, one flag) are required; any missing means a dry run. Unset both variables afterwards.
The script reserves each call's `max_cost_usd` in `data/processed/intelligence_p3/pilot_spend.json` before sending it and
refuses if spent + max_cost would pass $0.25; the file persists, so repeated runs share one cap (delete only with founder
approval to deliberately re-authorise). It stops at the first error (no retries), prints no credentials (the `monid` CLI holds its own login),
and archives each response to `data/raw/nba/intel_p3/monid_pilot1_<UTC>_<tag>.json` (immutable, manifest line with
`retrieved_at`, tag, `max_cost_usd`).

## 3. What it collects
Pilot A: 100 windows x 2 pages of X search results (anyapi lynx, $0.0004/call). Pilot B: about 20 accounts x 3 date probes
(crawl4ai, $0.00031/call) to learn archive depth. Fields used: post id, `createdUtc`/`created`, author, text (stored raw for
rule-based extraction, never republished), reply/repost flags. Engagement and follower counts are ignored.

## 4. Timestamp checks (done after the run, before any metric)
- Post time must parse and satisfy created < tip and created > window start; failures counted, not repaired.
- `retrieved_at` (archive clock) recorded separately; all pilot rows are backfill: flag `backfill=1`, apply a +10 minute lag.
- Duplicates and reposts collapsed by post id and text hash; deleted-post survivorship cannot be observed and is stated.
- Cross-check 20 random posts against the account's public timeline page only if allowed; no scraping beyond the pilot.

## 5. Evaluation (feasibility, not skill)
As in the script's printed plan: (i) coverage share of team-games with a relevant pre-tip post, (ii) usable-timestamp share,
(iii) lead time versus the official status change, (iv) SD of the extracted signal shift (feeds the power calculation in
the proposal, section 5). No log loss is computed. GO if (i) >= 60% and (iii) >= 25% of change events; the full study
(cap $10, `max_cost_usd` on every call) needs a new, separate authorisation and a pre-registration written first.

## 6. Stop rules
Stop immediately on: any API error; ledger at cap; a billed price above the inspected price; unexpected billing of a "free" call;
more than 50% empty pages in the first 20 A calls; any sign of access blocking or terms notice from the provider (do not retry or
rotate routes); founder withdrawal. A failed pilot is a data-access result: H-INT-E10 stays untested, nothing more is spent,
and the prospective free archive continues.
