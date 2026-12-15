import { test } from "node:test";
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { readLedger, scoreForecast, wilson } from "../lib/ledger.ts";

const repo = path.resolve(import.meta.dirname, "../..");

test("chain written by apex.ledger verifies here; tampering is detected", () => {
  const dir = mkdtempSync(path.join(tmpdir(), "apex-ledger-"));
  try {
    const file = path.join(dir, "f.jsonl");
    // Floats such as 1.0 and 1e-7, non-ASCII text and a nested "hash" key all differ between JS and Python serialisers.
    execFileSync("uv", ["run", "--no-sync", "python", "-B", "-c",
      "import sys,pathlib\nfrom apex import ledger\np=pathlib.Path(sys.argv[1])\n" +
      "for i in range(3): ledger._append_many(p,[{'event_id':f't{i}','x':1.0,'y':1e-7,'note':'é — \"q\"','d':{'hash':'n','z':[1.0,2]}}],lambda r:r['event_id'])\n" +
      "assert ledger.verify(p)==3", file], { cwd: repo });
    const good = readFileSync(file, "utf8");
    assert.deepEqual(readLedger(good).chain, { ok: true, count: 3, brokenAt: null, reason: null });
    assert.equal(readLedger(good.replace('"t1"', '"t9"')).chain.brokenAt, 1);
    const lines = good.trim().split("\n");
    assert.equal(readLedger([lines[0], lines[2]].join("\n")).chain.ok, false);
    assert.equal(readLedger(good + "{partial").chain.brokenAt, 3);
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test("forecast scoring derives only unambiguous quantities", () => {
  const d = { p_home: 0.8, margin_mean: 5, margin_q05: -10, margin_q95: 20, total_mean: 44 };
  const s = scoreForecast(d, { home_score: 24, away_score: 17 });
  assert.equal(s.y, 1); assert.equal(s.margin, 7); assert.equal(s.marginError, -2); assert.equal(s.cover90, true);
  assert.ok(Math.abs(s.brier! - 0.04) < 1e-12 && Math.abs(s.logLoss! + Math.log(0.8)) < 1e-12);
  assert.equal(scoreForecast(d).brier, null);
  assert.equal(scoreForecast(d, { home_score: 20, away_score: 20 }).y, null);
  assert.equal(scoreForecast({ p_a: 0.6 }, { winner: "Somebody" }).y, null);
  const w = wilson(5, 10);
  assert.ok(Math.abs(w.lo - 0.2366) < 1e-3 && Math.abs(w.hi - 0.7634) < 1e-3);
});
