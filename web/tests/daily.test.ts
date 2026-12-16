import { test } from "node:test";
import assert from "node:assert/strict";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { dailyView, intervalSpan, tooFew } from "../lib/daily.ts";

const now = Date.parse("2026-12-15T12:00:00Z");
const fresh = "2026-12-15T11:00:00Z";

test("dailyView: missing report is empty, never a success", () => {
  assert.equal(dailyView(null, now).state, "empty");
  assert.equal(dailyView(undefined, now).forecasts.length, 0);
});

test("dailyView: insufficient evidence keeps its reasons; ok without forecasts degrades to insufficient", () => {
  const a = dailyView({ status: "insufficient_evidence", generated_at: fresh, status_reasons: ["frame stale", 3], forecasts: [{ x: 1 }] }, now);
  assert.equal(a.state, "insufficient"); assert.deepEqual(a.reasons, ["frame stale", "3"]); assert.equal(a.forecasts.length, 0, "forecasts of an insufficient report are not shown");
  assert.equal(dailyView({ status: "ok", generated_at: fresh, forecasts: [] }, now).state, "insufficient");
  const ok = dailyView({ status: "ok", generated_at: fresh, forecasts: [{ a: 1 }, null, "x"] }, now);
  assert.equal(ok.state, "ok"); assert.equal(ok.forecasts.length, 1); assert.equal(ok.stale, false);
});

test("dailyView: unknown status is invalid; old or unreadable timestamps are stale; synthetic flag carried", () => {
  assert.equal(dailyView({ status: "great", generated_at: fresh }, now).state, "invalid");
  assert.equal(dailyView({ status: "ok", generated_at: "2026-12-14T00:00:00Z", forecasts: [{}] }, now).stale, true);
  assert.equal(dailyView({ status: "ok", generated_at: "junk", forecasts: [{}] }, now).stale, true);
  assert.equal(dailyView({ status: "ok", synthetic: true, generated_at: fresh, forecasts: [{}] }, now).synthetic, true);
});

test("intervalSpan and tooFew guard bad input", () => {
  assert.deepEqual(intervalSpan([-0.1, 1.2]), { lo: 0, hi: 1 });
  assert.equal(intervalSpan([0.6, 0.4]), null); assert.equal(intervalSpan(["a", 1]), null); assert.equal(intervalSpan(null), null);
  assert.equal(tooFew(10), true); assert.equal(tooFew(50), false); assert.equal(tooFew(undefined), true);
});

test("committed demo daily report (when present) is labelled synthetic and shaped for the page", () => {
  const p = path.resolve(import.meta.dirname, "../../examples/demo_data/artifacts/export/daily_report.json");
  assert.ok(existsSync(p), "demo daily_report.json exists");
  const rep = JSON.parse(readFileSync(p, "utf8"));
  assert.equal(rep.synthetic, true);
  const v = dailyView(rep, Date.parse("2026-12-15T12:00:00Z"));
  assert.equal(v.state, "ok"); assert.ok(v.forecasts.length >= 1 && v.forecasts.length <= 8); assert.equal(v.stale, false);
  for (const f of v.forecasts) { assert.ok(intervalSpan(f.probability.interval95_approx)); assert.ok(f.model_agreement && f.freshness && f.prospective.length); }
  assert.ok(/SYNTHETIC/.test(JSON.stringify(rep)));
});
