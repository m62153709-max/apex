/** "runs" simulator: independent negative-binomial run totals (research/PROTOCOL.md). */
import { gamma, makeRng, poisson, runBernoulli } from "./rng.ts";

export interface RunsSim {
  kind: "runs";
  teams: { id: string; name: string; off_mult: number; def_mult: number }[];
  starters: { name: string; team: string; run_mult: number }[];
  parks: { name: string; factor: number }[];
  base_runs: number; home_mult: number; dispersion_r: number; temp_coef: number; wind_out_coef: number;
}
export interface RunsScenario {
  home: string; away: string; homeStarter: string; awayStarter: string; park: string;
  tempF: number; windOut: number;
}

export function runMeans(sim: RunsSim, s: RunsScenario) {
  const h = sim.teams.find((t) => t.id === s.home), a = sim.teams.find((t) => t.id === s.away);
  if (!h || !a) throw new Error("unknown team");
  const starter = (name: string, team: string) =>
    sim.starters.find((x) => x.name === name && x.team === team)?.run_mult ?? 1;
  const park = sim.parks.find((p) => p.name === s.park)?.factor ?? 1;
  const env = park * Math.exp(sim.temp_coef * (s.tempF - 70) + sim.wind_out_coef * s.windOut);
  return {
    home: sim.base_runs * h.off_mult * a.def_mult * starter(s.awayStarter, s.away) * env * sim.home_mult,
    away: sim.base_runs * a.off_mult * h.def_mult * starter(s.homeStarter, s.home) * env,
  };
}

/** NegBin PMF with mean mu and size r (variance mu + mu²/r), for k = 0..max. */
export function negbinPmf(mu: number, r: number, max = 60): number[] {
  const out = [Math.pow(r / (r + mu), r)];
  for (let k = 1; k <= max; k++) out.push(out[k - 1] * ((k - 1 + r) / k) * (mu / (r + mu)));
  return out;
}

export function runsExact(muH: number, muA: number, r: number, max = 80) {
  const h = negbinPmf(muH, r, max), a = negbinPmf(muA, r, max);
  let win = 0, tie = 0, loss = 0;
  const total = new Array(2 * max + 1).fill(0);
  for (let i = 0; i <= max; i++)
    for (let j = 0; j <= max; j++) {
      const p = h[i] * a[j];
      total[i + j] += p;
      if (i > j) win += p; else if (i < j) loss += p; else tie += p;
    }
  const mass = win + tie + loss;
  return { home: h, away: a, total, pHomeAhead: win / mass, pTie: tie / mass, pAwayAhead: loss / mass,
    /** Ties split in proportion to decided outcomes (extra innings are not modelled). */
    pHome: win / (win + loss), truncated: 1 - mass };
}

/** Gamma–Poisson Monte Carlo; ties are redrawn, matching the proportional tie split of runsExact. */
export function simulateRuns(muH: number, muA: number, r: number, n: number, seed: number) {
  const rng = makeRng(seed);
  const draw = (mu: number) => poisson(rng, (gamma(rng, r) * mu) / r);
  return runBernoulli(n, () => {
    for (let i = 0; i < 10000; i++) {
      const h = draw(muH), a = draw(muA);
      if (h !== a) return h > a ? 1 : 0;
    }
    return 0.5;
  });
}
