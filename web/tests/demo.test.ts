import { test } from "node:test";
import assert from "node:assert/strict";
import { mkdtempSync, mkdirSync, readFileSync, readdirSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { DEMO_BANNER, clockFor, readDemoManifest, resolveRoot } from "../lib/root.ts";
import { KINDS, auditSummary } from "../lib/audit.ts";
import { readLedger } from "../lib/ledger.ts";
import { groupUpcoming } from "../lib/upcoming.ts";

const web = path.resolve(import.meta.dirname, "..");
const demoDir = path.resolve(web, "../examples/demo_data");

test("resolveRoot: real mode ignores the demo directory; demo mode honours APEX_DATA_DIR", () => {
  assert.deepEqual(resolveRoot({}, web), { root: path.resolve(web, ".."), demo: false });
  assert.deepEqual(resolveRoot({ APEX_ROOT: "/data/apex" }, web), { root: "/data/apex", demo: false });
  assert.deepEqual(resolveRoot({ APEX_DEMO: "1" }, web), { root: demoDir, demo: true });
  assert.equal(resolveRoot({ APEX_DEMO: "true", APEX_DATA_DIR: "/tmp/x" }, web).root, "/tmp/x");
  assert.equal(resolveRoot({ APEX_DEMO: "0", APEX_DATA_DIR: "/tmp/x" }, web).demo, false);
  assert.equal(resolveRoot({ APEX_DEMO: "1", APEX_ROOT: "/real" }, web).root, demoDir, "demo mode must never read the real root");
});

test("demo clock is frozen at the manifest reference time; real mode and bad manifests use the wall clock", () => {
  const dir = mkdtempSync(path.join(tmpdir(), "apex-demo-"));
  try {
    assert.equal(clockFor({ root: dir, demo: false }, 5), 5);
    assert.equal(clockFor({ root: dir, demo: true }, 5), 5, "no manifest");
    writeFileSync(path.join(dir, "DEMO_MANIFEST.json"), "{not json");
    assert.equal(readDemoManifest(dir), null);
    assert.equal(clockFor({ root: dir, demo: true }, 5), 5, "malformed manifest");
    writeFileSync(path.join(dir, "DEMO_MANIFEST.json"), JSON.stringify({ reference_time: "2026-12-15T12:00:00+00:00" }));
    assert.equal(clockFor({ root: dir, demo: true }, 5), Date.UTC(2026, 11, 15, 12));
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test("auditSummary counts a status as Validated or Replicated only with an audit record", () => {
  const s = auditSummary([
    { sport: "NBA", status: "Replicated", audit: {} }, { sport: "nba", status: "Replicated" }, { sport: "nfl", status: "Validated", audit: {} },
    { sport: "nfl", status: "Rejected" }, { sport: "nfl", status: "Inconclusive", audit: {} }, {},
  ]);
  assert.equal(s.total.total, 6); assert.equal(s.total.audited, 3); assert.equal(s.total.unaudited, 3);
  assert.equal(s.total.byKind.replicated, 1); assert.equal(s.total.byKind.validated, 1);
  assert.equal(s.total.byKind.preliminary, 2, "unaudited Replicated and the empty row are Preliminary");
  assert.equal(s.bySport.find((r) => r.sport === "nba")!.byKind.replicated, 1);
  assert.equal(KINDS.reduce((n, k) => n + s.total.byKind[k], 0), 6);
  assert.equal(auditSummary([]).total.total, 0);
});

test("committed demo data: verifiable chain, synthetic labels, upcoming events at the frozen clock, small", () => {
  const manifest = readDemoManifest(demoDir)!;
  assert.ok(manifest, "DEMO_MANIFEST.json present");
  assert.equal(manifest.synthetic, true);
  assert.equal(manifest.banner, DEMO_BANNER);
  const f = readLedger(readFileSync(path.join(demoDir, "artifacts/ledger/forecasts.jsonl"), "utf8"));
  const o = readLedger(readFileSync(path.join(demoDir, "artifacts/ledger/outcomes.jsonl"), "utf8"));
  assert.ok(f.chain.ok && o.chain.ok, "hash chains verify with the same code the terminal uses");
  assert.ok(f.records.every((r) => /^demo-/.test(r.model_version) && r.limitations.some((l: string) => /SYNTHETIC/.test(l))));
  const now = clockFor({ root: demoDir, demo: true });
  const up = groupUpcoming(f.records, o.records, now);
  assert.ok(up.length >= 10);
  assert.ok(up.some((e) => e.versions.length >= 2), "some upcoming event carries several model versions");
  assert.ok(f.records.some((r) => r.kind === "player"));
  const size = (d: string): number => readdirSync(d, { withFileTypes: true }).reduce((n, e) => n + (e.isDirectory() ? size(path.join(d, e.name)) : statSync(path.join(d, e.name)).size), 0);
  assert.ok(size(demoDir) < 2_000_000, "demo data stays under 2 MB");
});
