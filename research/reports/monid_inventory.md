# Monid inventory and design for news/social signals (2026-12-14)

Prices are what `monid_discover` / `monid_inspect` returned today; they can change. Only $0 endpoints were run:
`sft /free/x/search` (2 runs, both 404 "nothing found", $0) and `tinyfish /free/search` (1 run, $0). Phase I also ran
`tinyfish /free/search` and `/free/fetch` at $0. No paid run, top-up or promo redemption. No personal data sent.
"Inspected" means the schema and limits were read; "listed" means only the discovery listing was seen.

## Providers
| Need | Provider / endpoint | Price per call (USD) | Historical depth | Limits | Seen |
|---|---|--:|---|---|---|
| X search | sft /free/x/search | 0 | Google-indexed, incomplete; `after:/before:` only; both probes returned nothing | 50/h, 200/day shared across social tools | inspected, run |
| X search | anyapi /twitter.search | 0.0004 (lynx) to 0.005 by route | X operators incl. `from:`, `since_time:`, `until_time:`; archive depth not stated | ~20 posts/page; route uptime 38-95% | inspected |
| X one account | crawl4ai /x/search | 0.00031 | `from:` with since/until dates; depth not stated | up to 100 posts | inspected |
| X search | scrapecreators /twitter/search-posts | 0.00188 | Google-indexed, incomplete | 11 pages | inspected |
| X timeline | anyapi /twitter.user_posts | 0.0003 | recent profile timeline | none stated | listed |
| Bluesky account | litescrape /bluesky/posts | 0.00015 | cursor paging of an account; status "degraded" | 100/page | inspected |
| Reddit search | sft /free/reddit/search | 0 | window filters only, 10 results, no date range | shared free limit | inspected |
| YouTube captions (pressers) | sft /free/youtube/transcript | 0 | per video; publish time needs a second call | shared free limit | inspected |
| Web/news search | tinyfish /free/search | 0 | `after_date`/`before_date`; returns publish dates (Jan 2025 probe returned dated articles) | 30/min, 500/h | inspected, run |
| Page text | tinyfish /free/fetch | 0 | live page only; no archive | 1,000 URLs/day; no anti-bot bypass | inspected |
| Google News | litescrape /google/news | 0.00015 | no date parameter in schema | 100 results | inspected |
| News archive | opoint /search | 0.06 | published-time window (`oldest`/`newest`), oldest-first; 256-char snippet only | 100/page | inspected |
| Other news | crawl4ai, everyinfra, search1api, cloro, serpapi /google/news; apollo | 0.00012-0.026 | not inspected | | listed |
| Sports data | serpapi /google/sports | 0.015 | scores/fixtures; no timestamped injury history found | | listed |
| Weather | crawl4ai /open-meteo/forecast | 0.00095 | current forecast only; Open-Meteo itself is free | | listed |
| Weather obs | weather-underground /get_historical_airport | 0.01 | airport observations, not forecasts | degraded | listed |

No provider found sells a point-in-time archive of injury designations or lineups with retrieval times.

## Terms concerns
- X, Reddit, YouTube and Bluesky scrapers on Monid are third parties. X's terms prohibit scraping without written
  consent, and buying through a broker does not change that. The compliant routes are the official APIs (paid for X;
  Bluesky's public API is open). The founder should decide this before any X trial.
- Publish dates from news search are the publisher's; pages are edited after publication. Never treat today's text
  of an old article as what was visible then.
- NBA statistics terms: non-commercial, no gambling use. NFL.com terms prohibit systematic retrieval (not collected).
  Open-Meteo free tier: non-commercial. ESPN JSON is undocumented.
- Store post ids, timestamps and extracted fields; do not republish post or article text.

## Architecture for beat reports, announcements, interviews and social
1. **Collect.** A fixed, versioned account list per team (team PR, league, named beat reporters), chosen before
   seeing outcomes. Poll accounts, not keywords. Raw responses go through `apex.data.fetch` (immutable, hashed,
   retrieval time). Prospective first; backfill only as a labelled, weaker tier.
2. **Two clocks.** `published_at` (source) and `retrieved_at` (ours). Prospective rows are usable from
   `retrieved_at`; backfilled rows from `published_at` + 10 minutes, and are flagged `backfill`.
3. **Extract.** One row per claim: event, team, player, claim type (availability, starting role, minutes limit,
   scheme/coaching, travel/illness), value, speaker, source post id. Rules first; any LLM extraction uses a frozen
   prompt and model id and sees one item at a time, with no date context or later items.
4. **Fact vs speculation.** `official_announcement` (team/league account), `direct_quote` (coach or player),
   `reporter_fact` (asserted, attributed), `reporter_expectation` ("expected", "likely", "hopes"), `rumor`.
   Expectations never overwrite an official status; they are separate features.
5. **Credibility.** Per source and claim type, scored only on claims resolved before the forecast time:
   Beta-smoothed hit rate against official status or box score, starting from a common prior. No hand-picked trust.
6. **Corroboration.** Count independent origins; reposts and "per X" citations collapse to the original. Store
   conflicts with official or other sources instead of resolving them silently.
7. **Leakage safeguards.** Join only rows with usable time < cutoff < event start; discard items mentioning the
   result; freeze account list and extraction rules before scoring; report deleted/edited-post coverage (backfills
   only show survivors); source weights are walk-forward.
8. **Testing.** Each signal is judged first at its mechanism, then at the game: (a) participation log loss for
   listed players against the latest official status as baseline; (b) minutes CRPS, using the basketball/football
   labs' player models with the signal added, not a new model; (c) game log loss against report-aware Elo. Power is
   far greater for (a); (c) is unlikely to be detectable within one season (INT-E06 found even official late
   changes too small to separate from zero with about 2,500 games).

## Paid trial for the founder to decide (not run)
**Hypothesis.** For NBA players listed Questionable or Doubtful, beat-reporter posts visible 90 minutes before tip
improve participation log loss over the official status at that time.

- Sample, 2025-26 official reports: 3,355 questionable/doubtful player-games in 1,662 team-games.
- Calls: one `from:a OR from:b OR from:c since_time until_time` search per team-game, assume 2 pages: about 3,300
  calls per season. At $0.0004 (lynx) about **$1.3**; at $0.0021 (badger fallback) about $7.
- Two seasons (one to fit source weights, one to test) plus a 100-call coverage pilot: about **$3 to $15**.
  Suggested hard cap **$20**, pass `maxCost` on every run.
- Not included: LLM extraction tokens, and staff time to fix the account list (about 90 handles).
- **Stop rule.** Run the pilot first ($0.04-0.21): proceed only if at least 60% of sampled team-games return a
  relevant pre-tip post and timestamps behave as bounded.
- **Decision threshold, preregistered before the pull:** log-loss improvement of at least 0.01 with date-clustered
  95% CI excluding zero.
- **Risks.** X terms (above); deleted posts are missing (survivorship); account list chosen with hindsight about
  who is reliable; engagement counts are post-event and must be dropped.
- **Free alternative.** Start archiving Bluesky public posts and the official feeds now; it answers the same
  question prospectively after about one season, with no cost and cleaner timestamps, if reporters post there.
