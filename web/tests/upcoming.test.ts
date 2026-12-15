import { test } from "node:test";
import assert from "node:assert/strict";
import { auditBadge, experimentIds } from "../lib/status.ts";
import { disagreement, groupUpcoming, isStale, latestPlayers, matchIntel, sampleNote, statsOf, gameIdOf, afterCutoff } from "../lib/upcoming.ts";
import { verdict } from "../lib/format.ts";

// Synthetic records: test inputs only, never shown by the terminal.
const now = Date.parse("2030-01-01T00:00:00Z");
const rec = (over: Record<string, unknown>) => ({
  seq: 0, event_id: "nba-1", sport: "nba", event_start: "2030-01-02T00:00:00Z", description: "Portland Trail Blazers at New York Knicks",
  model_version: "a", generated_at: "2029-12-31T00:00:00Z", information_cutoff: "2029-12-31T00:00:00Z",
  distribution: { p_home: 0.6 }, factors: [], ...over,
});

test("only an audit record can make a model Validated or Replicated", () => {
  assert.equal(auditBadge("Validated", false).kind, "preliminary");
  assert.equal(auditBadge("Validated", true).kind, "validated");
  assert.equal(auditBadge("Replicated", true).kind, "replicated");
  assert.match(auditBadge("Rejected", false).label, /unaudited/);
  assert.equal(auditBadge(undefined, false).kind, "preliminary");
  assert.deepEqual(experimentIds("BB-E06+INT-E01"), ["BB-E06", "INT-E01"]);
});

test("upcoming groups vintages, skips started, finished and player records", () => {
  const fs = [
    rec({ horizon: "T-7d" }),
    rec({ seq: 1, horizon: "T-24h", generated_at: "2029-12-31T12:00:00Z", distribution: { p_home: 0.7 }, factors: { alternative_p_home: { elo: 0.5 } } }),
    rec({ seq: 2, model_version: "b", distribution: { p_home: 0.65 } }),
    rec({ seq: 3, event_id: "nba-old", event_start: "2029-12-30T00:00:00Z" }),
    rec({ seq: 4, event_id: "nba-done" }),
    rec({ seq: 5, event_id: "nba-1:p7", kind: "player" }),
  ];
  const [e, ...rest] = groupUpcoming(fs, [{ event_id: "nba-done" }], now);
  assert.equal(rest.length, 0);
  assert.equal(e.latest.seq, 1);
  assert.equal(e.vintages.length, 3);
  assert.deepEqual(e.versions.map((v) => v.seq), [1, 2]);
  assert.ok(Math.abs(e.disagreement!.spread - 0.2) < 1e-12);
  assert.equal(e.disagreement!.points.length, 3);
  assert.equal(disagreement([rec({ distribution: {} })]), null);
});

test("injury items attach only with matching sport, time and team", () => {
  const e = { eventId: "nba-1", sport: "nba", start: "2030-01-02T00:00:00Z", latest: rec({}) };
  const item = (headline: string, over = {}) => ({ sport: "NBA", headline, source: "x", event_time: "2030-01-02T00:30:00Z", published_at: "2030-01-01T00:00:00Z", ...over });
  const got = matchIntel(e, [item("Knicks guard questionable"), item("Portland centre out"), item("Lakers forward out"), item("Knicks news", { sport: "NFL" }), item("Knicks news", { event_time: "2030-01-09T00:00:00Z" })]);
  assert.equal(got.length, 2);
  assert.equal(afterCutoff(got[0], e.latest), true);
  assert.equal(matchIntel(e, [item("unnamed", { event: "nba-1", published_at: null }), item("Knicks", { event: "nba-2" })]).length, 1);
  assert.equal(afterCutoff({ published_at: null, retrieved_at: "2030-01-01T00:00:00Z" }, e.latest), true);
  const nfl = { eventId: "n", sport: "nfl", start: e.start, latest: rec({ description: "PIT at JAX, 2026 week 14" }) };
  assert.equal(matchIntel(nfl, [item("Steelers RB is questionable", { sport: "NFL" })]).length, 1);
});

test("players, samples, staleness and week-clustered verdicts", () => {
  const p = latestPlayers([
    rec({ event_id: "nba-1:p7", kind: "player" }),
    rec({ seq: 9, event_id: "nba-1:p7", kind: "player", generated_at: "2029-12-31T06:00:00Z" }),
    rec({ seq: 10 }),
  ]);
  assert.deepEqual(p.map((x) => x.seq), [9]);
  assert.equal(gameIdOf("nba-1:p7"), "nba-1");
  assert.equal(gameIdOf("2026_14_PIT_JAX:p00-0033"), "2026_14_PIT_JAX");
  assert.deepEqual(statsOf({ p_play: 0.9, pts: { q50: 10 }, note: {} }), ["pts"]);
  assert.equal(sampleNote(1), "too few to interpret");
  assert.equal(sampleNote(500), null);
  assert.equal(isStale(undefined, now), true);
  assert.equal(isStale("2029-12-31T12:00:00Z", now), false);
  assert.equal(isStale("2029-12-29T00:00:00Z", now), true);
  assert.equal(verdict({ ci95: [-0.2, -0.1] }).tone, "good");
  assert.equal(verdict({ ci95: [-0.2, -0.1], ci95_week: [-0.3, 0.01] }).tone, "flat");
});
