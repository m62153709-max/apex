import { test } from "node:test";
import assert from "node:assert/strict";
import { healthView, pausedLabs } from "../lib/compare.ts";

test("pausedLabs reports only non-empty string reasons", () => {
  assert.deepEqual(pausedLabs({ espn: { paused: "policy hold", errors: [] }, nba: { errors: [] }, x: { paused: "" }, y: null }), [{ lab: "espn", reason: "policy hold" }]);
  assert.deepEqual(pausedLabs(undefined), []);
});

test("healthView marks a paused plugin as paused, distinct from ok and error; errors still win", () => {
  const now = Date.parse("2026-12-15T12:00:00Z");
  const t = "2026-12-15T11:00:00Z";
  const hv = healthView({ as_of: t, plugins: {
    a: { outcome: "ok", last_run_finished: t, errors: [] },
    b: { outcome: "paused", paused: "SYNTHETIC reason", last_run_finished: t, errors: [] },
    c: { outcome: "error", paused: "x", last_run_finished: t, errors: ["boom"] },
  } }, now);
  const o = Object.fromEntries(hv.plugins.map((p) => [p.name, p]));
  assert.equal(o.a.outcome, "ok");
  assert.equal(o.b.outcome, "paused");
  assert.equal(o.b.paused, "SYNTHETIC reason");
  assert.equal(o.c.outcome, "error");
});
