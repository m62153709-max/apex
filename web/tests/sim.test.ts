import { test } from "node:test";
import assert from "node:assert/strict";
import { makeRng, gamma, poisson, normal } from "../lib/sim/rng.ts";
import { normCdf, marginParams, simulateMargin, histogram, type MarginSim } from "../lib/sim/margin.ts";
import { gameProb, tiebreakProb, setOutcomes, matchExact, simulateMatch } from "../lib/sim/tennis.ts";
import { runMeans, runsExact, negbinPmf, simulateRuns, type RunsSim } from "../lib/sim/runs.ts";

const near = (a: number, b: number, tol = 1e-9) => assert.ok(Math.abs(a - b) <= tol, `${a} != ${b} (tol ${tol})`);
const sum = (v: number[]) => v.reduce((a, b) => a + b, 0);
const mc = (pts: { est: number; se: number }[], exact: number) => near(pts.at(-1)!.est, exact, 4 * pts.at(-1)!.se);

test("rng is deterministic per seed and uniform in [0,1)", () => {
  const a = makeRng(7), b = makeRng(7), c = makeRng(8);
  const x = Array.from({ length: 100 }, a), y = Array.from({ length: 100 }, b);
  assert.deepEqual(x, y);
  assert.notDeepEqual(x, Array.from({ length: 100 }, c));
  assert.ok(x.every((v) => v >= 0 && v < 1));
});

test("samplers have the right moments", () => {
  const r = makeRng(1), N = 200_000;
  const mean = (f: () => number) => { let s = 0; for (let i = 0; i < N; i++) s += f(); return s / N; };
  near(mean(() => normal(r)), 0, 0.01);
  near(mean(() => normal(r) ** 2), 1, 0.02);
  near(mean(() => gamma(r, 4.5)), 4.5, 0.03);
  near(mean(() => gamma(r, 0.5)), 0.5, 0.01);
  near(mean(() => poisson(r, 4.2)), 4.2, 0.03);
  near(mean(() => poisson(r, 75)), 75, 0.1);
});

test("normal cdf matches reference values", () => {
  near(normCdf(0), 0.5);
  near(normCdf(1), 0.8413447460685429, 1e-9);
  near(normCdf(-1.959964), 0.025, 1e-6);
  near(normCdf(3), 0.9986501019683699, 1e-9);
  near(normCdf(5), 0.9999997133484281, 1e-9);
});

const margin: MarginSim = {
  kind: "margin", home_adv: 2, sigma_margin: 12, total_mean: 220, sigma_total: 18,
  teams: [{ id: "h", name: "H", rating: 3 }, { id: "a", name: "A", rating: -1 }],
  adjustments: [{ key: "rest", label: "rest", coef_margin: 0.5, coef_total: -1, min: -3, max: 3, step: 1, default: 0, evidence: "assumption" }],
  players: [{ id: "p", name: "P", team: "h", margin_impact: 4, evidence: "estimated" }, { id: "q", name: "Q", team: "a", margin_impact: 1, evidence: "estimated" }],
};

test("margin model follows the protocol formula", () => {
  const base = marginParams(margin, { home: "h", away: "a", neutral: false, values: {}, out: [] });
  near(base.margin, 6); near(base.total, 220); near(base.pHome, normCdf(0.5));
  const s = marginParams(margin, { home: "h", away: "a", neutral: true, values: { rest: 2 }, out: ["p", "q"] });
  near(s.margin, 4 + 1 - 4 + 1); near(s.total, 218);
});

test("margin Monte Carlo agrees with the exact value and is reproducible", () => {
  const a = simulateMargin(6, 12, 100_000, 3), b = simulateMargin(6, 12, 100_000, 3);
  assert.deepEqual(a.convergence, b.convergence);
  assert.equal(a.convergence.at(-1)!.n, 100_000);
  mc(a.convergence, normCdf(0.5));
  near(sum(histogram(a.draws, -30, 40, 35)), 1, 1e-9);
});

test("tennis game, tiebreak and set probabilities", () => {
  near(gameProb(0.5), 0.5);
  near(gameProb(0.6), 0.7357292307692, 1e-9);
  near(gameProb(1), 1); near(gameProb(0), 0);
  near(tiebreakProb(0.65, 0.65), 0.5);
  near(tiebreakProb(0.65, 0.6) + tiebreakProb(0.6, 0.65), 1, 1e-9);
  near(tiebreakProb(0.5, 0.5, 10), 0.5);
  const a = setOutcomes(0.66, 0.6, true), b = setOutcomes(0.66, 0.6, false);
  near(sum(a.map((o) => o.p)), 1);
  // Set win probability does not depend on who serves first.
  near(sum(a.filter((o) => o.aWins).map((o) => o.p)), sum(b.filter((o) => o.aWins).map((o) => o.p)));
});

test("tennis match distribution is coherent and symmetric", () => {
  for (const bo of [3, 5] as const) {
    const m = matchExact(0.66, 0.61, bo);
    near(sum(m.setScores.map((s) => s.p)), 1); near(sum(m.totalGames.map((s) => s.p)), 1);
    near(m.pMatch + matchExact(0.61, 0.66, bo).pMatch, 1);
    near(matchExact(0.63, 0.63, bo).pMatch, 0.5);
    const s = m.pSet;
    near(m.pMatch, bo === 3 ? s * s * (3 - 2 * s) : s ** 3 * (10 - 15 * s + 6 * s * s));
  }
});

test("tennis point simulation agrees with the Markov chain", () => {
  mc(simulateMatch(0.67, 0.62, 3, 60_000, 11), matchExact(0.67, 0.62, 3).pMatch);
  mc(simulateMatch(0.64, 0.63, 5, 30_000, 12, 10), matchExact(0.64, 0.63, 5, 10).pMatch);
});

const runs: RunsSim = {
  kind: "runs", base_runs: 4.5, home_mult: 1.04, dispersion_r: 4, temp_coef: 0.004, wind_out_coef: 0.008,
  teams: [{ id: "h", name: "H", off_mult: 1.1, def_mult: 0.9 }, { id: "a", name: "A", off_mult: 0.95, def_mult: 1.05 }],
  starters: [{ name: "ace", team: "a", run_mult: 0.8 }], parks: [{ name: "big", factor: 0.95 }],
};

test("runs means follow the protocol formula", () => {
  const m = runMeans(runs, { home: "h", away: "a", homeStarter: "", awayStarter: "ace", park: "big", tempF: 80, windOut: 5 });
  const env = 0.95 * Math.exp(0.004 * 10 + 0.008 * 5);
  near(m.home, 4.5 * 1.1 * 1.05 * 0.8 * env * 1.04);
  near(m.away, 4.5 * 0.95 * 0.9 * env);
});

test("negative binomial PMF, exact win probability and simulation agree", () => {
  const p = negbinPmf(4.5, 4, 200);
  near(sum(p), 1, 1e-9);
  near(sum(p.map((v, k) => v * k)), 4.5, 1e-6);
  near(sum(p.map((v, k) => v * (k - 4.5) ** 2)), 4.5 + 4.5 ** 2 / 4, 1e-5);
  const e = runsExact(5, 4, 4);
  near(e.pHomeAhead + e.pTie + e.pAwayAhead, 1); near(sum(e.total), 1 - e.truncated, 1e-9);
  near(runsExact(4, 4, 4).pHome, 0.5);
  mc(simulateRuns(5, 4, 4, 100_000, 5), e.pHome);
});
