import { test } from "node:test";
import assert from "node:assert/strict";
import { boardRows, compareEvents, eventState, healthView, isPhase3Id, ageLabel, previouslyExamined, prospectiveRows, repeatNote, variantsTried } from "../lib/compare.ts";

// Synthetic fixtures: test inputs only, never shown by the terminal.
const now = Date.parse("2030-01-02T00:00:00Z");
const rec = (over: Record<string, unknown>) => ({
  seq: 0, event_id: "e1", sport: "NBA", event_start: "2030-01-03T00:00:00Z", description: "A at B", model_version: "m1", experiment_id: "BB-E01+X-E02",
  generated_at: "2030-01-01T00:00:00Z", distribution: { p_home: 0.6, margin_mean: 3, margin_q05: -10, margin_q95: 16 }, factors: {}, ...over,
});

test("compareEvents groups models per event, latest vintage, alternatives and spread", () => {
  const fs = [
    rec({}), rec({ seq: 1, generated_at: "2030-01-01T06:00:00Z", distribution: { p_home: 0.7, margin_mean: 5 } }),
    rec({ seq: 2, model_version: "m2", distribution: { p_home: 0.5, margin_mean: -1 }, factors: { alternative_p_home: { elo: 0.4, bad: "x" } } }),
    rec({ seq: 3, event_id: "solo" }), rec({ seq: 4, event_id: "e1:p1", kind: "player" }), rec({ seq: 5, event_id: "tennis", sport: "tennis" }),
  ];
  const all = compareEvents(fs, [{ event_id: "solo" }]);
  assert.equal(all.length, 3);
  const e = all[0];
  assert.equal(e.eventId, "e1");
  assert.equal(e.models.length, 2);
  assert.equal(e.models.find((m) => m.version === "m1")!.p, 0.7);
  assert.equal(e.models.find((m) => m.version === "m1")!.nVintages, 2);
  assert.deepEqual(e.models.find((m) => m.version === "m2")!.alternatives, [["elo", 0.4]]);
  assert.ok(Math.abs(e.pSpread! - 0.3) < 1e-12);
  assert.equal(e.marginSpread, 6);
  assert.deepEqual(e.models[0].experimentIds, ["BB-E01", "X-E02"]);
  assert.equal(all.find((x) => x.eventId === "solo")!.scored, true);
  assert.deepEqual(compareEvents(fs, [], { sport: "nba", multiOnly: true }).map((x) => x.eventId), ["e1"]);
  assert.equal(eventState({ scored: false, start: "2030-01-03T00:00:00Z" }, now), "pending");
  assert.equal(eventState({ scored: false, start: "2029-01-03T00:00:00Z" }, now), "started");
});

test("phase III ids, previously-examined flag and variants tried", () => {
  for (const id of ["BB-E19", "NFL-E22", "MLB-E20", "TEN-E17", "MATH-E25", "BB-E30"]) assert.equal(isPhase3Id(id), true, id);
  for (const id of ["BB-E18", "NFL-E21", "MLB-E19", "TEN-E16", "MATH-E24", "INT-E30", "junk"]) assert.equal(isPhase3Id(id), false, id);
  assert.equal(previouslyExamined({ dataset: { test_period: "2025-2027 (previously examined seasons)" } }), true);
  assert.equal(previouslyExamined({ weaknesses: ["no fresh holdout exists"] }), true);
  assert.equal(previouslyExamined({ dataset: { test_period: "2028" }, weaknesses: [] }), false);
  assert.equal(variantsTried({ meta: { n_variants_tried: 12 } }), 12);
  assert.equal(variantsTried({}), null);
});

test("boardRows keeps comparisons with baseline, primary and delta; Phase III is never audited unless it has an audit", () => {
  const e = (over: Record<string, unknown>) => ({ id: "BB-E19", sport: "NBA", agent: "basketball", baseline: "a", primary: "b", phase: 3, status: "Preliminary", audit: null,
    delta_test: { mean: -0.1, ci95: [-0.2, -0.05], n: 10 }, scores: { test: { loss_metric: "log_loss" } }, dataset: { test_period: "x (previously examined)" }, ...over });
  const rows = boardRows([e({}), e({ id: "T-E1", baseline: null }), e({ id: "NFL-E3", sport: "nfl", phase: 2, audit: { audited_at: "2026-12-01" }, status: "Validated" })]);
  assert.deepEqual(rows.map((r) => r.id), ["BB-E19", "NFL-E3"]);
  assert.equal(rows[0].phase3, true); assert.equal(rows[0].audited, false); assert.equal(rows[0].prev, true);
  assert.match(rows[0].author, /unaudited/);
  assert.equal(rows[0].metric, "log_loss"); assert.equal(rows[0].variants, null);
  assert.equal(boardRows([e({})], { sport: "nfl" }).length, 0);
});

test("prospectiveRows separates records, games and dates and tolerates missing data", () => {
  const h = { n_records: 22, n_games: 11, n_dates: 1, design_effect_records_per_game: 2, metric: { name: "crps", value: 7.8, ci95_game: [4, 11], ci95_date: null },
    calibration: { coverage80: 0.7, pit_hist: [1, 2], bins: [{ lo: 0, hi: 1 }] } };
  const rows = prospectiveRows({ models: { v1: { sport: "nba", targets: { margin: { ...h, by_horizon: { "T-24h": h } }, win: h } }, v2: { sport: "nfl", targets: {} } } });
  assert.equal(rows.length, 2);
  assert.equal(rows[0].horizon, "T-24h"); assert.equal(rows[1].horizon, "all");
  assert.deepEqual(rows[0].ciGame, [4, 11]); assert.equal(rows[0].ciDate, null);
  assert.match(repeatNote(rows[0]), /22 records are only 11 games/);
  assert.equal(repeatNote({ nRecords: 5, nGames: 5, nDates: 5 }), "");
  assert.match(repeatNote({ nRecords: 5, nGames: 5, nDates: 1 }), /not independent/);
  assert.deepEqual(prospectiveRows(null), []);
  assert.deepEqual(prospectiveRows({ models: "bad" }), []);
});

test("healthView flags stale and missing data explicitly", () => {
  assert.equal(healthView(null, now).present, false);
  assert.equal(healthView(null, now).fileStale, true);
  const h = {
    as_of: "2029-12-25T00:00:00Z", scheduler: { state: "running", runs: 3, last_exit_code: "0", slots_local: ["07:00"] },
    last_successful_cycle: { finished: "2030-01-01T10:00:00Z", ledger_records: 5 }, last_cycle: { ok: false }, next_expected_slot_local: "2030-01-01T18:00:00-05:00",
    plugins: { a: { outcome: "ok", last_run_finished: "2029-12-31T23:00:00Z", new_records: 2, offered: 3, errors: [] }, b: { outcome: "error", errors: ["x"] } },
    last_data_refresh: { "nba: espn": "2030-01-01T20:00:00Z", "tennis: archive": "2029-12-01T00:00:00Z", "plain": "2030-01-01T22:00:00Z" }, warnings: ["w"],
  };
  const v = healthView(h, now);
  assert.equal(v.fileStale, true);
  assert.equal(v.lastSuccess.stale, false);
  assert.equal(v.lastCycleOk, false);
  assert.equal(v.nextSlotPassed, true);
  assert.equal(v.plugins[1].stale, true); assert.equal(v.plugins[1].errors, 1);
  assert.deepEqual(v.sources.map((s) => [s.sport, s.name, s.stale]), [["", "plain", false], ["nba", "espn", false], ["tennis", "archive", true]]);
  assert.deepEqual(v.mostRecentRefresh, { name: "plain", at: "2030-01-01T22:00:00Z" });
  assert.deepEqual(v.warnings, ["w"]);
  assert.equal(ageLabel(null), "unknown age"); assert.equal(ageLabel(0.5), "30 min ago"); assert.equal(ageLabel(72), "3.0 d ago");
});
