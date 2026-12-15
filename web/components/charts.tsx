/** Hand-built SVG charts. Pure functions: usable from server and client components. */
import { isNum } from "@/lib/format";

const S1 = "var(--s1)", S2 = "var(--s2)";

function ticks(lo: number, hi: number, n = 5): number[] {
  const raw = (hi - lo) / n || 1;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw)!;
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-6; t += step) out.push(+(Math.round(t / step) * step).toPrecision(10));
  return out;
}
const lin = (d0: number, d1: number, r0: number, r1: number) => (v: number) => r0 + ((v - d0) / (d1 - d0 || 1)) * (r1 - r0);
function domain(values: number[], pad = 0.08): [number, number] {
  let lo = Math.min(...values), hi = Math.max(...values);
  if (!(hi > lo)) { const d = Math.abs(lo) * 0.05 || 0.5; lo -= d; hi += d; }
  const p = (hi - lo) * pad;
  return [lo - p, hi + p];
}
const short = (v: number) => (Math.abs(v) >= 10000 ? `${v / 1000}k` : String(+v.toPrecision(4)));

export function Legend({ items }: { items: { label: string; color: string; shape?: "line" | "box" }[] }) {
  return (
    <ul className="legend">
      {items.map((i) => <li key={i.label}><span className={i.shape ?? "line"} style={{ background: i.color }} />{i.label}</li>)}
    </ul>
  );
}

export interface ForestRow { label: string; mean: number; lo: number; hi: number; note?: string; href?: string }
/** Difference from baseline with 95% CI; zero is the baseline. Rows share one axis, so share one loss metric. */
export function Forest({ rows, unit, width: W = 760, labelWidth: L = 250 }: { rows: ForestRow[]; unit: string; width?: number; labelWidth?: number }) {
  const R = 68, H = 26;
  const [lo, hi] = domain([0, ...rows.flatMap((r) => [r.lo, r.hi])]);
  const x = lin(lo, hi, L, W - R), height = rows.length * H + 34;
  return (
    <svg className="chart" viewBox={`0 0 ${W} ${height}`} style={{ maxWidth: W }} role="img" aria-label={`Change in ${unit} against baseline with 95% confidence intervals`}>
      {ticks(lo, hi, W < 700 ? 4 : 6).map((t) => (
        <g key={t}>
          <line x1={x(t)} x2={x(t)} y1={0} y2={rows.length * H} className="grid" />
          <text x={x(t)} y={rows.length * H + 13} textAnchor="middle" className="tick">{short(t)}</text>
        </g>
      ))}
      <line x1={x(0)} x2={x(0)} y1={0} y2={rows.length * H} className="ref" />
      {rows.map((r, i) => {
        const cy = i * H + H / 2;
        const body = (
          <g>
            <title>{`${r.label}: Δ ${r.mean.toFixed(4)} [${r.lo.toFixed(4)}, ${r.hi.toFixed(4)}]${r.note ? " · " + r.note : ""}`}</title>
            <rect x={0} y={i * H} width={W} height={H} className="hit" />
            <text x={L - 10} y={cy + 4} textAnchor="end" className="lab">{r.label.length > 36 ? r.label.slice(0, 35) + "…" : r.label}</text>
            <line x1={x(r.lo)} x2={x(r.hi)} y1={cy} y2={cy} stroke={S1} strokeWidth={2} />
            <circle cx={x(r.mean)} cy={cy} r={4.5} fill={S1} className="ring" />
            <text x={W - R + 8} y={cy + 4} className="tick">{(r.mean > 0 ? "+" : "") + r.mean.toFixed(4)}</text>
          </g>
        );
        return r.href ? <a key={r.label} href={r.href}>{body}</a> : <g key={r.label}>{body}</g>;
      })}
      <text x={(L + W - R) / 2} y={height - 4} textAnchor="middle" className="axis-title">Δ {unit} vs baseline · left of dashed line is better</text>
    </svg>
  );
}

export interface Bin { lo: number; hi: number; n: number; mean_p: number; freq: number; freq_lo: number; freq_hi: number }
export function Calibration({ series }: { series: { name: string; bins: Bin[] }[] }) {
  const W = 400, H = 400, L = 46, T = 10, P = 340;
  const x = lin(0, 1, L, L + P), y = lin(0, 1, T + P, T);
  const color = [S1, S2];
  const maxN = Math.max(1, ...series.flatMap((s) => s.bins.map((b) => b.n)));
  return (
    <div>
      {series.length > 1 && <Legend items={series.map((s, i) => ({ label: s.name, color: color[i] }))} />}
      <svg className="chart" viewBox={`0 0 ${W} ${H}`} style={{ maxWidth: W }} role="img" aria-label="Reliability diagram with 95% Wilson intervals">
        {[0, 0.2, 0.4, 0.6, 0.8, 1].map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={T} y2={T + P} className="grid" />
            <line x1={L} x2={L + P} y1={y(t)} y2={y(t)} className="grid" />
            <text x={x(t)} y={T + P + 15} textAnchor="middle" className="tick">{t}</text>
            <text x={L - 7} y={y(t) + 4} textAnchor="end" className="tick">{t}</text>
          </g>
        ))}
        <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} className="ref" />
        {series.slice(0, 2).map((s, i) => {
          const off = series.length > 1 ? (i ? 3 : -3) : 0;
          return (
            <g key={s.name}>
              <polyline fill="none" stroke={color[i]} strokeWidth={1.5} points={s.bins.map((b) => `${x(b.mean_p) + off},${y(b.freq)}`).join(" ")} />
              {s.bins.map((b) => (
                <g key={b.lo}>
                  <title>{`${s.name} · bin ${b.lo.toFixed(1)}–${b.hi.toFixed(1)} · n=${b.n} · predicted ${b.mean_p.toFixed(3)} · observed ${b.freq.toFixed(3)} [${b.freq_lo.toFixed(3)}, ${b.freq_hi.toFixed(3)}]`}</title>
                  <line x1={x(b.mean_p) + off} x2={x(b.mean_p) + off} y1={y(b.freq_lo)} y2={y(b.freq_hi)} stroke={color[i]} strokeWidth={1.5} opacity={0.65} />
                  <circle cx={x(b.mean_p) + off} cy={y(b.freq)} r={3 + 3 * Math.sqrt(b.n / maxN)} fill={color[i]} className="ring" />
                </g>
              ))}
            </g>
          );
        })}
        <text x={L + P / 2} y={H - 8} textAnchor="middle" className="axis-title">mean predicted probability</text>
        <text transform={`translate(12 ${T + P / 2}) rotate(-90)`} textAnchor="middle" className="axis-title">observed frequency (95% Wilson)</text>
      </svg>
    </div>
  );
}

/** Loss by season for up to two series (primary, baseline). */
export function SeasonLines({ seasons, series, unit }: { seasons: string[]; series: { name: string; values: (number | null)[] }[]; unit: string }) {
  const all = series.flatMap((s) => s.values).filter((v): v is number => isNum(v));
  if (!all.length) return <p className="muted">No per-season values.</p>;
  const W = 480, H = 260, L = 58, R = 16, T = 10, B = 40;
  const [lo, hi] = domain(all, 0.15);
  const x = (i: number) => (seasons.length === 1 ? (L + W - R) / 2 : lin(0, seasons.length - 1, L + 16, W - R - 16)(i));
  const y = lin(lo, hi, H - B, T);
  const color = [S1, S2];
  return (
    <div>
      <Legend items={series.map((s, i) => ({ label: s.name, color: color[i] }))} />
      <svg className="chart" viewBox={`0 0 ${W} ${H}`} style={{ maxWidth: W }} role="img" aria-label={`${unit} by season`}>
        {ticks(lo, hi).map((t) => (
          <g key={t}><line x1={L} x2={W - R} y1={y(t)} y2={y(t)} className="grid" /><text x={L - 7} y={y(t) + 4} textAnchor="end" className="tick">{short(t)}</text></g>
        ))}
        {seasons.map((s, i) => (i % Math.ceil(seasons.length / 10) === 0 ? <text key={s} x={x(i)} y={H - B + 16} textAnchor="middle" className="tick">{s}</text> : null))}
        {series.slice(0, 2).map((s, k) => (
          <g key={s.name}>
            <polyline fill="none" stroke={color[k]} strokeWidth={2} points={s.values.map((v, i) => (isNum(v) ? `${x(i)},${y(v)}` : "")).join(" ")} />
            {s.values.map((v, i) => v !== null && isNum(v) && (
              <circle key={i} cx={x(i)} cy={y(v)} r={4} fill={color[k]} className="ring"><title>{`${s.name} · ${seasons[i]} · ${unit} ${v.toFixed(4)}`}</title></circle>
            ))}
          </g>
        ))}
        <text x={(L + W - R) / 2} y={H - 6} textAnchor="middle" className="axis-title">season · {unit} (lower is better; axis not zero-based)</text>
      </svg>
    </div>
  );
}

export interface DistSeries { name: string; values: number[] }
/** Overlaid discrete distributions as step outlines; labels[i] names bin i. */
export function Distribution({ labels, series, title, tickEvery, markAt }: { labels: string[]; series: DistSeries[]; title: string; tickEvery?: number; markAt?: number }) {
  const W = 620, H = 230, L = 48, R = 10, T = 8, B = 40;
  const max = Math.max(1e-9, ...series.flatMap((s) => s.values)) * 1.08;
  const y = lin(0, max, H - B, T), bw = (W - L - R) / labels.length;
  const color = [S2, S1];
  const every = tickEvery ?? Math.max(1, Math.ceil(labels.length / 12));
  const path = (v: number[]) => v.map((p, i) => `${i ? "L" : "M"}${L + i * bw} ${y(p)}H${L + (i + 1) * bw}`).join("");
  return (
    <div>
      <Legend items={series.map((s, i) => ({ label: s.name, color: color[i] }))} />
      <svg className="chart" viewBox={`0 0 ${W} ${H}`} style={{ maxWidth: W }} role="img" aria-label={title}>
        {ticks(0, max, 4).map((t) => (
          <g key={t}><line x1={L} x2={W - R} y1={y(t)} y2={y(t)} className="grid" /><text x={L - 7} y={y(t) + 4} textAnchor="end" className="tick">{+(t * 100).toPrecision(3)}%</text></g>
        ))}
        {markAt !== undefined && <line x1={L + markAt * bw} x2={L + markAt * bw} y1={T} y2={H - B} className="ref" />}
        {series.length > 1 && <path d={`${path(series[1].values)}V${y(0)}H${L}Z`} fill={color[1]} opacity={0.12} />}
        {/* baseline is drawn last and dashed, so it stays visible where the two coincide */}
        {series.map((s, i) => ({ s, i })).reverse().map(({ s, i }) => (
          <path key={s.name} d={path(s.values)} fill="none" stroke={color[i]} strokeWidth={i ? 2 : 1.5} strokeDasharray={i ? undefined : "4 3"} />
        ))}
        {labels.map((l, i) => (
          <g key={i}>
            <title>{`${l}: ` + series.map((s) => `${s.name} ${(s.values[i] * 100).toFixed(2)}%`).join(" · ")}</title>
            <rect x={L + i * bw} y={T} width={bw} height={H - B - T} className="hit" />
            {i % every === 0 && <text x={L + (i + 0.5) * bw} y={H - B + 15} textAnchor="middle" className="tick">{l}</text>}
          </g>
        ))}
        <text x={(L + W - R) / 2} y={H - 6} textAnchor="middle" className="axis-title">{title}</text>
      </svg>
    </div>
  );
}

/** Running Monte Carlo estimate with ±1.96 SE band and the exact value as reference (log n axis). */
export function Convergence({ points, exact, label }: { points: { n: number; est: number; se: number }[]; exact: number; label: string }) {
  if (points.length < 2) return null;
  const W = 620, H = 220, L = 52, R = 88, T = 10, B = 40;
  const last = points[points.length - 1];
  const half = Math.max(5 * points[Math.floor(points.length / 4)].se, 0.005);
  const lo = Math.max(0, exact - half), hi = Math.min(1, exact + half);
  const x = lin(Math.log10(points[0].n), Math.log10(last.n), L, W - R), y = lin(lo, hi, H - B, T);
  const cy = (v: number) => Math.max(T, Math.min(H - B, y(v)));
  const px = (n: number) => x(Math.log10(n));
  const band = points.map((p) => `${px(p.n)},${cy(p.est + 1.96 * p.se)}`).join(" ") + " " +
    [...points].reverse().map((p) => `${px(p.n)},${cy(p.est - 1.96 * p.se)}`).join(" ");
  return (
    <svg className="chart" viewBox={`0 0 ${W} ${H}`} style={{ maxWidth: W }} role="img" aria-label={label}>
      {ticks(lo, hi, 4).map((t) => (
        <g key={t}><line x1={L} x2={W - R} y1={y(t)} y2={y(t)} className="grid" /><text x={L - 7} y={y(t) + 4} textAnchor="end" className="tick">{+(t * 100).toFixed(2)}%</text></g>
      ))}
      {[100, 1000, 10000, 100000].filter((n) => n >= points[0].n && n <= last.n).map((n) => (
        <text key={n} x={px(n)} y={H - B + 15} textAnchor="middle" className="tick">{n.toLocaleString("en-US")}</text>
      ))}
      <polygon points={band} fill={S1} opacity={0.16} />
      <line x1={L} x2={W - R} y1={y(exact)} y2={y(exact)} className="ref" />
      <polyline fill="none" stroke={S1} strokeWidth={2} points={points.map((p) => `${px(p.n)},${cy(p.est)}`).join(" ")} />
      {points.map((p) => (
        <circle key={p.n} cx={px(p.n)} cy={cy(p.est)} r={6} className="hit"><title>{`n=${p.n.toLocaleString("en-US")} · ${(p.est * 100).toFixed(2)}% ± ${(1.96 * p.se * 100).toFixed(2)} pts`}</title></circle>
      ))}
      <text x={W - R + 6} y={y(exact) + 4} className="tick">exact {(exact * 100).toFixed(1)}%</text>
      <text x={(L + W - R) / 2} y={H - 6} textAnchor="middle" className="axis-title">{label} · draws (log scale) · band ±1.96 MC standard error</text>
    </svg>
  );
}

/** p(home) of every recorded model on one fixed 0–1 axis. Filled: recorded forecast; hollow: alternative model. */
export function ProbStrip({ points }: { points: { name: string; p: number; role: string }[] }) {
  const W = 200, H = 16, x = lin(0, 1, 6, W - 6);
  return (
    <svg className="strip-chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={points.map((p) => `${p.name} ${(p.p * 100).toFixed(1)}%`).join(", ")}>
      <line x1={x(0)} x2={x(1)} y1={H / 2} y2={H / 2} stroke="var(--rule-2)" />
      <line x1={x(0.5)} x2={x(0.5)} y1={2} y2={H - 2} stroke="var(--ink-3)" strokeDasharray="2 2" />
      {[...points].sort((a) => (a.role === "recorded" ? 1 : -1)).map((p) => (
        <circle key={p.name} cx={x(p.p)} cy={H / 2} r={p.role === "recorded" ? 4.5 : 3.5} fill={p.role === "recorded" ? S1 : "var(--page)"} stroke={p.role === "recorded" ? "var(--page)" : S2} strokeWidth={1.5}>
          <title>{`${p.name}: ${(p.p * 100).toFixed(1)}%`}</title>
        </circle>
      ))}
    </svg>
  );
}

export interface Quantiles { mean?: number; q05: number; q10: number; q25: number; q50: number; q75: number; q90: number; q95: number }
/** One stat: 5–95% whisker, 10–90% bar, 25–75% box, median tick, mean dot, on its own zero-based axis. */
export function QuantileBox({ stat, q }: { stat: string; q: Quantiles }) {
  const W = 620, H = 52, L = 70, R = 16, cy = 18;
  const hi = Math.max(q.q95, q.mean ?? 0) * 1.08 || 1, lo = Math.min(0, q.q05);
  const x = lin(lo, hi, L, W - R);
  const title = `${stat}: 5% ${short(q.q05)}, 25% ${short(q.q25)}, median ${short(q.q50)}, 75% ${short(q.q75)}, 95% ${short(q.q95)}${isNum(q.mean) ? `, mean ${short(q.mean)}` : ""}`;
  return (
    <svg className="chart" viewBox={`0 0 ${W} ${H}`} style={{ maxWidth: W }} role="img" aria-label={title}>
      <title>{title}</title>
      <text x={0} y={cy + 4} className="lab">{stat}</text>
      {ticks(lo, hi, 6).map((t) => (
        <g key={t}><line x1={x(t)} x2={x(t)} y1={4} y2={32} className="grid" /><text x={x(t)} y={46} textAnchor="middle" className="tick">{short(t)}</text></g>
      ))}
      <line x1={x(q.q05)} x2={x(q.q95)} y1={cy} y2={cy} stroke={S1} strokeWidth={1.5} />
      <rect x={x(q.q10)} y={cy - 4} width={Math.max(1, x(q.q90) - x(q.q10))} height={8} fill={S1} opacity={0.3} />
      <rect x={x(q.q25)} y={cy - 9} width={Math.max(1, x(q.q75) - x(q.q25))} height={18} fill={S1} opacity={0.5} />
      <line x1={x(q.q50)} x2={x(q.q50)} y1={cy - 11} y2={cy + 11} stroke="var(--ink)" strokeWidth={2} />
      {isNum(q.mean) && <circle cx={x(q.mean)} cy={cy} r={4} fill={S2} className="ring" />}
    </svg>
  );
}

/** Cumulative distribution through the recorded quantiles (straight segments between them, nothing extrapolated). */
export function QuantileCdf({ stat, points }: { stat: string; points: { level: number; value: number }[] }) {
  const W = 620, H = 260, L = 48, R = 14, T = 10, B = 40;
  const [lo, hi] = domain(points.map((p) => p.value));
  const x = lin(lo, hi, L, W - R), y = lin(0, 1, H - B, T);
  return (
    <svg className="chart" viewBox={`0 0 ${W} ${H}`} style={{ maxWidth: W }} role="img" aria-label={`Cumulative distribution of ${stat}`}>
      {[0, 0.25, 0.5, 0.75, 1].map((t) => (
        <g key={t}><line x1={L} x2={W - R} y1={y(t)} y2={y(t)} className="grid" /><text x={L - 7} y={y(t) + 4} textAnchor="end" className="tick">{t * 100}%</text></g>
      ))}
      {ticks(lo, hi, 7).map((t) => <text key={t} x={x(t)} y={H - B + 16} textAnchor="middle" className="tick">{short(t)}</text>)}
      <polyline fill="none" stroke={S1} strokeWidth={2} points={points.map((p) => `${x(p.value)},${y(p.level)}`).join(" ")} />
      {points.map((p) => (
        <circle key={p.level} cx={x(p.value)} cy={y(p.level)} r={4} fill={S1} className="ring"><title>{`P(${stat} ≤ ${short(p.value)}) = ${p.level * 100}%`}</title></circle>
      ))}
      <text x={(L + W - R) / 2} y={H - 6} textAnchor="middle" className="axis-title">{stat} · cumulative probability at the recorded quantiles</text>
    </svg>
  );
}
