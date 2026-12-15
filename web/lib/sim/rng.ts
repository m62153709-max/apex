/** Seeded PRNG (sfc32 seeded via splitmix32) and samplers. Deterministic for a given seed. */
export type Rng = () => number;

export function makeRng(seed: number): Rng {
  let s = seed >>> 0;
  const split = () => {
    s = (s + 0x9e3779b9) | 0;
    let t = s ^ (s >>> 16);
    t = Math.imul(t, 0x21f0aaad);
    t ^= t >>> 15;
    t = Math.imul(t, 0x735a2d97);
    return (t ^ (t >>> 15)) >>> 0;
  };
  let a = split(), b = split(), c = split(), d = split();
  return () => {
    const t = (((a + b) | 0) + d) | 0;
    d = (d + 1) | 0;
    a = b ^ (b >>> 9);
    b = (c + (c << 3)) | 0;
    c = (c << 21) | (c >>> 11);
    c = (c + t) | 0;
    return (t >>> 0) / 4294967296;
  };
}

export function normal(rng: Rng): number {
  const u = 1 - rng(); // (0,1]
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
}

/** Marsaglia–Tsang gamma(shape, 1). */
export function gamma(rng: Rng, shape: number): number {
  if (shape < 1) return gamma(rng, shape + 1) * Math.pow(1 - rng(), 1 / shape);
  const d = shape - 1 / 3, c = 1 / Math.sqrt(9 * d);
  for (;;) {
    const x = normal(rng);
    const v = Math.pow(1 + c * x, 3);
    if (v > 0 && Math.log(1 - rng()) < 0.5 * x * x + d - d * v + d * Math.log(v)) return d * v;
  }
}

/** Knuth Poisson, splitting large means to avoid underflow. */
export function poisson(rng: Rng, mean: number): number {
  let n = 0;
  while (mean > 30) { n += poisson(rng, 30); mean -= 30; }
  const L = Math.exp(-mean);
  let p = 1;
  for (;;) {
    p *= rng();
    if (p <= L) return n;
    n++;
  }
}

export interface ConvergencePoint { n: number; est: number; se: number }

/** Running estimate of a probability at log-spaced checkpoints, with binomial Monte Carlo standard error. */
export function runBernoulli(n: number, draw: () => number, points = 48): ConvergencePoint[] {
  const marks = new Set<number>();
  const first = Math.min(100, n);
  for (let i = 0; i <= points; i++) marks.add(Math.round(first * Math.pow(n / first, i / points)));
  const out: ConvergencePoint[] = [];
  let sum = 0;
  for (let i = 1; i <= n; i++) {
    sum += draw();
    if (marks.has(i)) {
      const est = sum / i;
      out.push({ n: i, est, se: Math.sqrt(Math.max(est * (1 - est), 0) / i) });
    }
  }
  return out;
}
