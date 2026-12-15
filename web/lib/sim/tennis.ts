/** "tennis" simulator: exact Markov chain over points → games → sets → match (iid points on serve). */
import { makeRng, runBernoulli } from "./rng.ts";

export interface TennisSim {
  kind: "tennis";
  surfaces: string[];
  tour_spw: Record<string, number> | Record<string, Record<string, number>>;
  players: { name: string; tour: string; serve: Record<string, number>; return: Record<string, number> }[];
}

/** tour_spw is {surface:x}; a {tour:{surface:x}} nesting is also accepted. Null when absent. */
export function tourSpw(sim: TennisSim, tour: string, surface: string): number | null {
  const flat = (sim.tour_spw as Record<string, unknown>)[surface];
  if (typeof flat === "number") return flat;
  const nested = (sim.tour_spw as Record<string, Record<string, number>>)[tour]?.[surface];
  return typeof nested === "number" ? nested : null;
}

/** P(holding serve) given probability p of winning each service point. */
export function gameProb(p: number): number {
  const q = 1 - p;
  const deuce = (p * p) / (p * p + q * q);
  return p ** 4 * (1 + 4 * q + 10 * q * q) + 20 * p ** 3 * q ** 3 * deuce;
}

/** P(A wins tiebreak). pa/pb: each player's point-win probability on own serve. A serves point 1. */
export function tiebreakProb(pa: number, pb: number, target = 7): number {
  const memo = new Map<number, number>();
  const rec = (i: number, j: number): number => {
    if (i >= target && i - j >= 2) return 1;
    if (j >= target && j - i >= 2) return 0;
    if (i === j && i >= target - 1) {
      // Each subsequent pair of points has one serve each.
      const win = pa * (1 - pb), lose = (1 - pa) * pb;
      return win + lose === 0 ? 0.5 : win / (win + lose);
    }
    const key = i * 100 + j;
    let v = memo.get(key);
    if (v === undefined) {
      const aServes = Math.floor((i + j + 1) / 2) % 2 === 0;
      const p = aServes ? pa : 1 - pb;
      v = p * rec(i + 1, j) + (1 - p) * rec(i, j + 1);
      memo.set(key, v);
    }
    return v;
  };
  return rec(0, 0);
}

export interface SetOutcome { aWins: boolean; games: number; p: number; score: string }

/** Full distribution of a set's final score. firstServerA: who serves the first game. */
export function setOutcomes(pa: number, pb: number, firstServerA: boolean, tbTarget = 7): SetOutcome[] {
  const holdA = gameProb(pa), holdB = gameProb(pb);
  const out: SetOutcome[] = [];
  let states = new Map<string, number>([["0,0", 1]]);
  while (states.size) {
    const next = new Map<string, number>();
    for (const [k, prob] of states) {
      const [i, j] = k.split(",").map(Number);
      const aServes = ((i + j) % 2 === 0) === firstServerA;
      if (i === 6 && j === 6) {
        const tb = aServes ? tiebreakProb(pa, pb, tbTarget) : 1 - tiebreakProb(pb, pa, tbTarget);
        out.push({ aWins: true, games: 13, p: prob * tb, score: "7-6" });
        out.push({ aWins: false, games: 13, p: prob * (1 - tb), score: "6-7" });
        continue;
      }
      const w = aServes ? holdA : 1 - holdB;
      for (const [ni, nj, p] of [[i + 1, j, prob * w], [i, j + 1, prob * (1 - w)]]) {
        if ((ni >= 6 && ni - nj >= 2) || ni === 7) out.push({ aWins: true, games: ni + nj, p, score: `${ni}-${nj}` });
        else if ((nj >= 6 && nj - ni >= 2) || nj === 7) out.push({ aWins: false, games: ni + nj, p, score: `${ni}-${nj}` });
        else next.set(`${ni},${nj}`, (next.get(`${ni},${nj}`) ?? 0) + p);
      }
    }
    states = next;
  }
  return out;
}

export interface MatchResult {
  pMatch: number; pSet: number; holdA: number; holdB: number; pTiebreak: number;
  setScores: { score: string; p: number }[];
  totalGames: { games: number; p: number }[];
}

export function matchExact(pa: number, pb: number, bestOf: 3 | 5, finalTb = 7, aServesFirst = true): MatchResult {
  const need = (bestOf + 1) / 2;
  const cache = new Map<string, SetOutcome[]>();
  const sets = (server: boolean, tb: number) => {
    const k = `${server}|${tb}`;
    let v = cache.get(k);
    if (!v) cache.set(k, (v = setOutcomes(pa, pb, server, tb)));
    return v;
  };
  type State = { a: number; b: number; server: boolean; games: number; p: number };
  let states: State[] = [{ a: 0, b: 0, server: aServesFirst, games: 0, p: 1 }];
  const scores = new Map<string, number>(), games = new Map<number, number>();
  while (states.length) {
    const next = new Map<string, State>();
    for (const s of states) {
      const deciding = s.a === need - 1 && s.b === need - 1;
      for (const o of sets(s.server, deciding ? finalTb : 7)) {
        const a = s.a + (o.aWins ? 1 : 0), b = s.b + (o.aWins ? 0 : 1);
        const g = s.games + o.games, p = s.p * o.p;
        if (a === need || b === need) {
          scores.set(`${a}-${b}`, (scores.get(`${a}-${b}`) ?? 0) + p);
          games.set(g, (games.get(g) ?? 0) + p);
          continue;
        }
        const server = o.games % 2 === 0 ? s.server : !s.server;
        const k = `${a},${b},${server},${g}`;
        const cur = next.get(k);
        if (cur) cur.p += p;
        else next.set(k, { a, b, server, games: g, p });
      }
    }
    states = [...next.values()];
  }
  const first = sets(aServesFirst, 7);
  const order = bestOf === 3 ? ["2-0", "2-1", "1-2", "0-2"] : ["3-0", "3-1", "3-2", "2-3", "1-3", "0-3"];
  return {
    pMatch: order.slice(0, order.length / 2).reduce((t, k) => t + (scores.get(k) ?? 0), 0),
    pSet: first.filter((o) => o.aWins).reduce((t, o) => t + o.p, 0),
    holdA: gameProb(pa), holdB: gameProb(pb),
    pTiebreak: first.filter((o) => o.games === 13).reduce((t, o) => t + o.p, 0),
    setScores: order.map((score) => ({ score, p: scores.get(score) ?? 0 })),
    totalGames: [...games].sort((x, y) => x[0] - y[0]).map(([g, p]) => ({ games: g, p })),
  };
}

/** Point-by-point Monte Carlo, an independent check on the exact chain. */
export function simulateMatch(pa: number, pb: number, bestOf: 3 | 5, n: number, seed: number, finalTb = 7) {
  const rng = makeRng(seed);
  const need = (bestOf + 1) / 2;
  const game = (p: number) => {
    let i = 0, j = 0;
    while (!((i >= 4 || j >= 4) && Math.abs(i - j) >= 2)) rng() < p ? i++ : j++;
    return i > j;
  };
  const tiebreak = (aFirst: boolean, target: number) => {
    let i = 0, j = 0;
    while (!((i >= target || j >= target) && Math.abs(i - j) >= 2)) {
      const aServes = (Math.floor((i + j + 1) / 2) % 2 === 0) === aFirst;
      rng() < (aServes ? pa : 1 - pb) ? i++ : j++;
    }
    return i > j;
  };
  return runBernoulli(n, () => {
    let a = 0, b = 0, server = true;
    while (a < need && b < need) {
      let i = 0, j = 0;
      for (;;) {
        if (i === 6 && j === 6) {
          tiebreak(server, a === need - 1 && b === need - 1 ? finalTb : 7) ? i++ : j++;
          server = !server;
          break;
        }
        const aWins = server ? game(pa) : !game(pb);
        server = !server;
        aWins ? i++ : j++;
        if ((i >= 6 || j >= 6) && Math.abs(i - j) >= 2) break;
        if (i === 7 || j === 7) break;
      }
      i > j ? a++ : b++;
    }
    return a > b ? 1 : 0;
  });
}
