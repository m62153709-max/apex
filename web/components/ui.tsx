import type { ReactNode } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { IS_DEMO, freshness, nowMs, type Problem } from "@/lib/data";
import { DASH, show, when } from "@/lib/format";
import type { Badge as BadgeInfo } from "@/lib/status";

/** One line stating how fresh the data behind every page is: newest ledger forecast, last daily cycle, newest export. */
export function Freshness() {
  const now = nowMs();
  const f = freshness();
  const part = (label: string, at: string | null) => {
    const t = at ? Date.parse(at) : NaN;
    const h = Number.isNaN(t) ? null : (now - t) / 3_600_000;
    const old = h === null || h > 24;
    return (
      <span key={label} className={old ? "stale" : undefined} title={at ?? "no timestamp"}>
        {label} {at ? `${when(at)} (${h === null ? "age unknown" : h < 1 ? `${Math.round(h * 60)} min` : h < 48 ? `${h.toFixed(1)} h` : `${(h / 24).toFixed(0)} d`} ago)` : DASH}{old && at ? " ▲" : ""}
      </span>
    );
  };
  return (
    <p className="fresh" aria-label="Data freshness">
      {IS_DEMO && <b className="demo-tag">SYNTHETIC</b>}
      {part("newest forecast", f.newestForecast)}
      {part("last daily cycle", f.lastCycle)}
      {part("newest export", f.newestExport)}
      {f.paused.length > 0 && <span className="paused" title={f.paused.map((x) => `${x.lab}: ${x.reason}`).join("\n")}>paused (policy): {f.paused.map((x) => `${x.lab}, ${x.reason}`).join("; ")}</span>}
    </p>
  );
}

export function Header({ title, note, children }: { title: string; note?: ReactNode; children?: ReactNode }) {
  return (
    <header className="page-head">
      <div><h1>{title}</h1>{note && <p className="lede">{note}</p>}<Freshness /></div>
      {children}
    </header>
  );
}

/** Legend of evidence labels. Shown wherever a status badge or an evidence class appears. */
export function StatusLegend() {
  const rows: [string, ReactNode, string][] = [
    ["Validated", <Tag key="a" tone="good">Validated</Tag>, "The independent auditor reran the work and its pre-registered test passed after multiple-testing correction. Nothing is Validated by its author."],
    ["Replicated", <Tag key="b" tone="repl">Replicated</Tag>, "The auditor reproduced the result from raw data, but it did not clear every pre-registered bar (for example the family-wise correction)."],
    ["Inconclusive", <Tag key="c" tone="warn">Inconclusive</Tag>, "The test could not distinguish the model from its baseline. This is a finding, not a failure to report."],
    ["Rejected", <Tag key="d" tone="bad">Rejected</Tag>, "The result failed, or the model was worse than its baseline. Kept in the archive."],
    ["Preliminary", <Tag key="e" tone="info">Preliminary</Tag>, "Saved by a lab, not yet independently reviewed. A lab's own score does not establish anything."],
    ["unaudited / audited", <Tag key="f" tone="flat">audited</Tag>, "A suffix stating whether an audit record exists for that experiment. A status without an audit record is only a lab's claim."],
  ];
  const classes: [string, ReactNode, string][] = [
    ["Historical (backtest)", <Tag key="g" tone="flat">historical</Tag>, "Scored on past seasons the model never trained on. Model Laboratory, Model Comparison (backtest tab)."],
    ["Prospective", <Tag key="h" tone="info">prospective</Tag>, "Recorded in the hash-chained ledger before the event, scored afterwards. Upcoming, Forecast Performance, Prospective Models."],
    ["Hypothetical", <Tag key="i" tone="hypo">hypothetical</Tag>, "Scenarios in the Simulation Studio. What a model implies under your inputs, never evidence and never a forecast."],
  ];
  return (
    <details className="legend-box">
      <summary>How to read the evidence labels</summary>
      <div>
        <Table cols={["Label", "Badge", { h: "Meaning", wrap: true }]} rows={rows.map(([a, b, c]) => [a, b, c])} />
        <Table cols={["Evidence class", "Marker", { h: "Meaning", wrap: true }]} rows={classes.map(([a, b, c]) => [a, b, c])}
          caption="The three classes are never pooled. A badge describes the evidence behind a backtest; it does not say how accurate a particular forecast will be. Research output, not betting advice." />
      </div>
    </details>
  );
}

export function Section({ title, aside, children, id }: { title: string; aside?: ReactNode; children: ReactNode; id?: string }) {
  return (
    <section className="block" id={id}>
      <div className="block-head"><h2>{title}</h2>{aside && <span className="aside">{aside}</span>}</div>
      {children}
    </section>
  );
}

export function Empty({ children, expects }: { children: ReactNode; expects?: string }) {
  return (
    <div className="empty">
      <p>{children}</p>
      {expects && <p className="expects">Read from <code>{expects}</code></p>}
    </div>
  );
}

export function Problems({ items }: { items: Problem[] }) {
  if (!items.length) return null;
  const uniq = [...new Map(items.map((p) => [p.file, p])).values()];
  return (
    <div className="notice warn" role="status">
      <b>Unreadable input.</b> These files are present but could not be parsed (possibly mid-write); reload to retry.
      <ul>{uniq.map((p) => <li key={p.file}><code>{p.file}</code> — {p.error}</li>)}</ul>
    </div>
  );
}

const TONES: Record<string, string> = {
  Validated: "good", Replicated: "repl", "Under independent review": "info", Preliminary: "info",
  Inconclusive: "warn", Rejected: "bad", "Data unavailable": "warn",
};
const ICON: Record<string, string> = { good: "●", repl: "◆", bad: "✕", warn: "▲", info: "◐", hypo: "◇", flat: "○", none: "·" };
export function Tag({ tone, children }: { tone?: string; children: ReactNode }) {
  const t = tone ?? (typeof children === "string" ? TONES[children] : undefined) ?? "flat";
  return <span className={`tag ${t}`}><i aria-hidden>{ICON[t] ?? "○"}</i>{children}</span>;
}

const BADGE_TONE = { validated: "good", replicated: "repl", preliminary: "info", inconclusive: "warn", rejected: "bad", hypothetical: "hypo" } as const;
export function Badge({ b }: { b: BadgeInfo }) {
  const t = BADGE_TONE[b.kind];
  return <span className={`tag badge ${t}`}><i aria-hidden>{ICON[t]}</i>{b.label}</span>;
}

export interface Col { h: ReactNode; num?: boolean; wrap?: boolean }
export function Table({ cols, rows, caption }: { cols: (Col | string)[]; rows: ReactNode[][]; caption?: ReactNode }) {
  const c = cols.map((x) => (typeof x === "string" ? { h: x } : x)) as Col[];
  return (
    <figure className="table">
      <div className="scroll" tabIndex={0} role="region" aria-label={typeof caption === "string" ? caption : "data table"}>
        <table>
          <thead><tr>{c.map((x, i) => <th key={i} className={x.num ? "num" : undefined} scope="col">{x.h}</th>)}</tr></thead>
          <tbody>
            {rows.map((r, i) => (
              <tr key={i}>{r.map((v, j) => <td key={j} className={[c[j]?.num ? "num" : "", c[j]?.wrap ? "wrap" : ""].join(" ").trim() || undefined}>{v ?? DASH}</td>)}</tr>
            ))}
          </tbody>
        </table>
      </div>
      {caption && <figcaption>{caption}</figcaption>}
    </figure>
  );
}

export function Facts({ items }: { items: [string, ReactNode][] }) {
  return <dl className="facts">{items.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v ?? DASH}</dd></div>)}</dl>;
}

export function Bullets({ value, none = "None recorded." }: { value: unknown; none?: string }) {
  const items = Array.isArray(value) ? value : value ? [value] : [];
  if (!items.length) return <p className="muted">{none}</p>;
  if (items.length === 1) return <p className="prose">{show(items[0])}</p>;
  return <ul className="prose">{items.map((v, i) => <li key={i}>{show(v)}</li>)}</ul>;
}

export function Md({ source }: { source: string }) {
  return (
    <div className="md">
      <ReactMarkdown
        remarkPlugins={[remarkGfm]}
        components={{
          // No remote resources at render time: images become their alt text.
          img: ({ alt }) => <span className="muted">[image: {alt || "unlabelled"}]</span>,
          a: ({ href, children }) =>
            href && /^https?:|^#/.test(href) ? <a href={href} rel="noreferrer noopener" target="_blank">{children}</a> : <span>{children}</span>,
          table: ({ children }) => <div className="scroll"><table>{children}</table></div>,
        }}
      >
        {source}
      </ReactMarkdown>
    </div>
  );
}

const href = (v: unknown) => typeof v === "string" && /^https?:\/\//.test(v);
function cell(v: unknown) {
  if (href(v)) return <a href={v as string} rel="noreferrer noopener" target="_blank">link</a>;
  return show(v);
}

/** Schema-tolerant renderer for research JSON whose shape is not fixed by the protocol. */
export function JsonView({ value, depth = 0 }: { value: unknown; depth?: number }) {
  if (Array.isArray(value)) {
    if (!value.length) return <p className="muted">Empty list.</p>;
    if (value.every((v) => v && typeof v === "object" && !Array.isArray(v))) {
      const keys = [...new Set(value.flatMap((v) => Object.keys(v as object)))];
      if (keys.length <= 6) return <Table cols={keys.map((k) => ({ h: k, wrap: true }))} rows={value.map((v: any) => keys.map((k) => cell(v[k])))} />;
      return <div className="records">{value.map((v, i) => <article key={i}><JsonView value={v} depth={depth + 1} /></article>)}</div>;
    }
    return <Bullets value={value} />;
  }
  if (value && typeof value === "object") {
    const o = value as Record<string, unknown>;
    if (Array.isArray(o.columns) && Array.isArray(o.rows))
      return <DataTable t={o as any} />;
    return (
      <dl className="kv">
        {Object.entries(o).map(([k, v]) => (
          <div key={k}><dt>{k.replace(/_/g, " ")}</dt><dd>{v && typeof v === "object" && depth < 4 ? <JsonView value={v} depth={depth + 1} /> : cell(v)}</dd></div>
        ))}
      </dl>
    );
  }
  return <p className="prose">{cell(value)}</p>;
}

/** A {title, columns, rows, note} table exactly as a lab exported it. */
export function DataTable({ t }: { t: { title?: string; columns?: unknown[]; rows?: unknown[][]; note?: string } }) {
  const cols = Array.isArray(t.columns) ? t.columns : [];
  const rows = Array.isArray(t.rows) ? t.rows : [];
  if (!cols.length || !rows.length) return <p className="muted">{t.title ?? "Table"}: no rows exported.</p>;
  const numeric = cols.map((_, j) => rows.every((r: any) => r?.[j] == null || typeof r[j] === "number"));
  return (
    <div>
      {t.title && <h3>{t.title}</h3>}
      <Table cols={cols.map((h, j) => ({ h: show(h), num: numeric[j] }))} rows={rows.map((r: any) => cols.map((_, j) => cell(r?.[j])))} caption={t.note} />
    </div>
  );
}

export const Stamp = ({ at }: { at: unknown }) => <span className="mono">{when(at)}</span>;
