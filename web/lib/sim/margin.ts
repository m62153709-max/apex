/** "margin" simulator: Gaussian home margin and total (research/PROTOCOL.md). */
import { makeRng, normal, runBernoulli, type ConvergencePoint } from "./rng.ts";

export interface Adjustment {
  key: string; label: string; unit?: string; coef_margin: number; coef_total: number;
  min: number; max: number; step: number; default: number; evidence: string; note?: string;
}
export interface MarginSim {
  kind: "margin";
  teams: { id: string; name: string; rating: number }[];
  home_adv: number; sigma_margin: number; total_mean: number; sigma_total: number;
  adjustments: Adjustment[];
  players: { id: string; name: string; team: string; margin_impact: number; evidence: string }[];
}
export interface MarginScenario {
  home: string; away: string; neutral: boolean;
  values: Record<string, number>; out: string[];
}

export function erf(x: number): number {
  // Series for small |x|, continued fraction for the tail: ~1e-12 accuracy.
  const a = Math.abs(x);
  if (a < 2.5) {
    let term = a, sum = a;
    for (let n = 1; n < 80; n++) {
      term *= -(a * a) / n;
      sum += term / (2 * n + 1);
    }
    return Math.sign(x) * (2 / Math.sqrt(Math.PI)) * sum;
  }
  let f = a;
  for (let n = 80; n >= 1; n--) f = a + n / 2 / f;
  return Math.sign(x) * (1 - Math.exp(-a * a) / (Math.sqrt(Math.PI) * f));
}
export const normCdf = (z: number) => 0.5 * (1 + erf(z / Math.SQRT2));

export function marginParams(sim: MarginSim, s: MarginScenario) {
  const home = sim.teams.find((t) => t.id === s.home);
  const away = sim.teams.find((t) => t.id === s.away);
  if (!home || !away) throw new Error("unknown team");
  let margin = home.rating - away.rating + (s.neutral ? 0 : sim.home_adv);
  let total = sim.total_mean;
  for (const a of sim.adjustments ?? []) {
    const v = s.values[a.key] ?? a.default;
    margin += a.coef_margin * v;
    total += a.coef_total * v;
  }
  for (const p of sim.players ?? []) {
    if (!s.out.includes(p.id)) continue;
    if (p.team === s.home) margin -= p.margin_impact;
    else if (p.team === s.away) margin += p.margin_impact;
  }
  return { margin, total, sigmaMargin: sim.sigma_margin, sigmaTotal: sim.sigma_total,
    pHome: normCdf(margin / sim.sigma_margin) };
}

/** Monte Carlo of P(home margin > 0). The same seed gives baseline and scenario common random numbers. */
export function simulateMargin(mean: number, sd: number, n: number, seed: number) {
  const rng = makeRng(seed);
  const draws = new Float64Array(n);
  let i = 0;
  const convergence: ConvergencePoint[] = runBernoulli(n, () => {
    const m = mean + sd * normal(rng);
    draws[i++] = m;
    return m > 0 ? 1 : 0;
  });
  return { draws, convergence };
}

export function histogram(draws: ArrayLike<number>, lo: number, hi: number, bins: number): number[] {
  const h = new Array(bins).fill(0);
  for (let i = 0; i < draws.length; i++) {
    const k = Math.floor(((draws[i] - lo) / (hi - lo)) * bins);
    h[Math.max(0, Math.min(bins - 1, k))] += 1;
  }
  return h.map((c) => c / draws.length);
}
