# Proposal: Monid reporter intelligence (INT-E10), 2026-12-15

Status: PROPOSAL ONLY. Nothing here was executed. This session ran no Monid endpoint at all (inspect/discover only), no
top-up, no promo. Wallet balance seen: $1.00 (not touched). Prices below are from `monid_inspect` today and can change.
Not betting advice; no odds are used as a target.

## 1. Hypothesis
**H-INT-E10.** For NBA players listed Questionable or Doubtful on the official injury report, credible team/league
official posts and named beat-reporter posts, timestamped before a fixed cutoff, improve the probability of playing
beyond (a) the latest official status at that cutoff and (b) the audited Phase II play model (BB-E09, Replicated at
-0.0233 log loss against a logistic model with absences).
Mechanism: the report is updated on a schedule; reporters relay practice/shootaround observations earlier or add
information (minutes limits, "expected to start"). Null: posts add nothing once official status and the BB-E09
features are known. Secondary (exploratory only, too few events): NFL starting-QB changes (about 270 games/season),
minutes limit (conditional on playing).
Not tested: generic fan sentiment (ignored by design), betting-market reactions.

## 2. Exact data required
- Accounts: a list frozen before any outcome is seen, versioned in `labs/intelligence/phase3/accounts_v1.json`:
  (1) the 30 NBA team official accounts, (2) NBA/league communications accounts, (3) up to 2 named beat reporters per
  team (about 60), picked by role (staff beat writer for that team's outlet) from public team media pages, not by
  past accuracy. About 90 handles. Credibility is learned walk-forward (Beta-smoothed hit rate on earlier claims),
  never hand-assigned.
- Fields kept: post id, `createdUtc` (post time), author handle, text (stored for extraction, never republished),
  reply/repost flags, retrieval time. Dropped: engagement counts (post-event), follower counts.
- Window: pre-tip posts for 2025-26 NBA team-games (about 1,230 games, 3,355 Q/D player-games per Phase II) and
  the 2026-27 season to date; each post used only if `createdUtc` < cutoff <= tip.
- Outcomes: participation from ESPN box scores already in `data/raw/nba`.

## 3. Source permissions and terms
- **X.** X's Terms of Service bar crawling or scraping the service "in any form, for any purpose" without prior
  written consent (confirmed today by several secondary sources; x.com/tos itself returned HTTP 402 to our fetch tool,
  so the exact current wording is NOT directly verified). The Monid X endpoints are third-party scrapers
  (anyapi, crawl4ai, litescrape, scrapecreators); their descriptions state scraping/"Google-indexed" sourcing and say
  nothing about X's consent. Buying through a broker does not change X's terms. Monid's own terms page could not be
  retrieved (404 at monid.ai/terms; no search hit), so what Monid warrants about provider legality is unknown.
  **Conclusion: the X route is a terms risk the founder must accept or refuse explicitly.** The compliant X route is
  the official paid X API, which is a larger spend than this proposal and is not requested.
- **Bluesky.** The AT Protocol public AppView (`public.api.bsky.app`) is an open, unauthenticated API. Paying Monid
  for Bluesky is unnecessary. A $0 probe today (3 requests, raw files in `data/raw/nba/intel_p3/`) showed cursor-paged
  full history with `createdAt` per post: Ian Rapoport back to 2026-11-29 and Howard Beck back to 2026-11-22 within
  the first 100 posts; about a third of those posts contained injury/availability keywords. Weakness: coverage is
  uncertain. Many "insider" handles are bots, mirrors or parodies (e.g. `shamsbot`, `chamssharania`), so every
  account must be verified by linkage from the outlet's own page before use; most NBA beat reporters are probably
  X-only.
- **Official team/league feeds.** Preferred and permitted: the NBA official injury report PDF and NBA lineup file
  (already archived, subject to the NBA terms discussed in `data_source_review.md`), team RSS or websites if their
  terms allow.
- Reddit, YouTube pressers, fan sentiment: excluded.
- Storage: ids, times, extracted fields; no republication of text.

## 4. What Monid endpoints can actually deliver (inspected)
| Need | Endpoint | Price | Time quality | Historical access | Limits / caveats |
|---|---|--:|---|---|---|
| One account, date window | crawl4ai `/x/search` (`from:acct since:D until:D`) | $0.00031/call, failed call free | `created` field | by day only (no clock time); up to 100 posts/call; depth not stated | `from:` one account, date granularity |
| Team-game window, many accounts | anyapi `/twitter.search`, route lynx | $0.0004/call (95.4% uptime); other routes $0.00055-$0.00501 | `createdUtc` epoch seconds; `since_time:`/`until_time:` supports clock windows | X advanced search, archive depth not stated; pages of about 20, can overlap, empty pages billed | operators need `Latest`; bare terms are ANDed; some routes degraded |
| Latest N from account | litescrape `/x/user-posts` $0.00015; crawl4ai `/x/user-tweets` $0.00013; anyapi `/twitter.user_posts` $0.0003 | cheap | `created_at`/`createdUtc` | latest only, cursor paging, depth unknown | not usable for point-in-time history except by prospective polling |
| Bluesky | litescrape `/bluesky/posts` $0.00015 (status degraded) | | `created_at` | cursor paging | same data free from the public API |
Post time is provided on every endpoint. Historical retrieval around past games is possible only through the search
endpoints (dates or epoch windows); timeline endpoints return the latest N. Whether X search returns posts that were
later deleted is unknowable (survivorship). Rate limits: none stated beyond per-endpoint pages; the free `sft` tools
(50/h, 200/day) are not needed. Not verified by running: actual completeness of archive search (a pilot question).

## 5. Minimum sample and power (assumptions stated; not measured)
Loss difference per player-game has SD about 0.25 when a post shifts the forecast (assumption; the pilot measures it);
cluster by game (about 2.2 Q/D players per team-game, design effect about 1.3).
n = (1.96+0.84)^2 * SD^2 / delta^2 * 1.3.
- Covered-row effect 0.03: about 700 player-games with a relevant post (7.84 x 0.0625 / 0.0009 x 1.3).
- Overall effect 0.01 with 30% coverage (covered effect about 0.033; overall per-row SD about 0.137): about 1,900 Q/D
  player-games in total; at 15% coverage (SD 0.097, same 0.01) about 960 rows suffice only if the covered effect is
  then 0.067, which is implausible, so assume the 30% case or a larger sample.
- One season holds about 3,355 Q/D player-games; 2026-27 so far holds roughly 1,000-1,200 (estimate).
So a 2025-26 season is enough at 30% coverage; at coverage below about 15% the study is underpowered and would be reported as an estimate only. SD 0.25 and coverage are assumptions, to be measured in the pilot.

## 6. Evaluation methodology (pre-registration to be written before the pull)
- Baselines, both reported: (a) latest official status at the cutoff as a calibrated lookup (status x team-day
  features); (b) BB-E09 with the same cutoff information, retuned on the same validation rows (Phase III rule:
  baseline tuned as hard as the challenger).
- Challenger: logit p = logit p_baseline + sum_k beta_k z_k, K <= 5 frozen indicator features from rule-based claim
  extraction (official/reporter fact/expectation x in/out/limited). No black-box ML, no LLM extraction in the primary
  (an LLM variant is a labelled secondary using a frozen prompt, one item at a time). Fit betas on 2025-26
  first half (or the pilot-free validation), evaluate once on the remainder plus 2026-27; if history is thinner than
  assumed, fit on the prospective archive.
- Primary: participation log loss at cutoff T-90 min, restricted to Q/D player-games; minimum effect -0.01 with
  date-clustered bootstrap 95% CI below 0. Secondary (Holm over 3): cutoffs T-3h and T-30min; covered rows only;
  conditional minutes CRPS using the existing basketball model with the signal as an extra feature.
- Falsification: CI includes 0 or point estimate above -0.01 -> Inconclusive; point estimate >= 0 -> Rejected.
  Placebo: the same pipeline with posts shifted 24h earlier; any "gain" there indicates leakage or a status proxy.
- Leakage controls: post time < cutoff; drop posts mentioning the game result or box score; corroboration collapses
  reposts; walk-forward source weights; report coverage by team and by deleted/survivor caveat; two clocks
  (`published_at`, `retrieved_at`). Backfill rows get a "backfill" flag and a +10 minute lag.
- Multiple testing: 1 primary, 3 Holm secondaries; every configuration looked at recorded in `n_variants_tried`.
- Prospective archive: if history is not accessible or deleted-post coverage is poor, start the archive now with
  Bluesky public API (free) and official feeds at the same cadence as the existing collector; the test is then run on
  rows with true `retrieved_at` after about 3 months (about 20 Q/D player-games per game day, so roughly 1,800 by mid-March; the 30%-coverage requirement is about 1,900), longer if coverage is lower.

## 7. Cost
| Item | Calls | Unit | Cost |
|---|--:|--:|--:|
| Pilot A, X coverage: 100 team-game windows, lynx, 2 pages | 200 | $0.0004 | $0.08 |
| Pilot B, X account history depth: 20 accounts, 3 date probes | 60 | $0.00031 | $0.02 |
| Pilot margin for retries and non-lynx routes (x3) | | | $0.20 |
| **Pilot cap** | | | **$0.25** |
| Full, team-game windows 2025-26: 1,230 games x 2 teams, 2 pages, lynx | about 4,900 | $0.0004 | $1.97 |
| Full, 2026-27 to date (about 330 games) | about 1,300 | $0.0004 | $0.52 |
| Account-history sweep, 90 accounts x about 25 pages x 2 seasons | about 4,500 | $0.00031 | $1.40 |
| Retries, route fallbacks (uptime 38-95%), price tiers up to $0.0021, x2.5 | | | about $5 |
| **Estimate** | | | **about $4-9** |
Excluded: LLM extraction tokens (none in the primary), analyst time to verify the account list. **Proposed maximum
cost cap: $10 total for the full study, $0.25 for the pilot, `max_cost_usd` set on every call.** Monid wallet top-up
fees or minimums are unknown (the $1.00 existing balance would cover the pilot); no top-up is requested here.

## 8. Cheaper pilot and failure meaning
- **Pilot 0 (free, no approval of spend, no X terms issue):** archive Bluesky public-API posts from verified official
  and reporter accounts into the prospective pipeline, and test coverage. Needs only founder agreement on the
  account list method. This already answers "do relevant pre-tip posts exist off X".
- **Pilot 1 (X, <= $0.25):** 100 randomly chosen 2025-26 Q/D team-games (sampled by date, not by outcome); measure (i)
  share with >= 1 relevant pre-tip post from the frozen list, (ii) share of posts with usable time, (iii) mean lead
  time before the official status change, (iv) SD of the extracted-signal shift. **Go** if coverage >= 60% of team-games
  (kept from the earlier inventory) and (iii) shows posts precede the status change in at least a quarter of change
  events. Otherwise stop; spend is capped at $0.25.
- **If the pilot fails:** we learn the X search route cannot supply point-in-time coverage at a usable rate (or has
  survivorship/timestamp defects). That is a data-access result, not evidence the hypothesis is false. We would rely
  on the prospective Bluesky/official archive, report H-INT-E10 as untested, and spend nothing more. The earlier null
  (INT-E06: official late changes add under 0.004 log loss at game level) means the game-level win model is not the
  place to expect a signal; the test stays at player participation.

## APPROVAL NEEDED
```
+--------------------------------------------------------------------------------+
| FOUNDER DECISIONS (nothing will be run until answered)                         |
| 1. X terms: accept or refuse using third-party X scrapers via Monid for a      |
|    private research pilot, given X's prohibition on scraping without consent?  |
|    Recommended: REFUSE X unless you accept the terms risk; use Bluesky/official |
|    feeds only (Pilot 0, $0).                                                   |
| 2. If X is accepted: approve Pilot 1 at a hard cap of $0.25 (existing $1.00    |
|    wallet balance suffices, no top-up).                                         |
| 3. Pre-approve the full study only conditionally on the Go rule: cap $10 total, |
|    max_cost_usd on every call.                                                 |
| 4. Approve the account-list method (team/league official + max 2 beat          |
|    reporters per team, chosen by role before outcomes).                        |
+--------------------------------------------------------------------------------+
```
