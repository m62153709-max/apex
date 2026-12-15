import Link from "next/link";
import { badgeLookup, experiments, ledger, type Problem, nowMs } from "@/lib/data";
import { fx, int, pct, signed, when } from "@/lib/format";
import { boardRows, compareEvents, eventState, modelCoverage } from "@/lib/compare";
import { auditBadge } from "@/lib/status";
import { Badge, Empty, Facts, Header, Problems, Section, Table, Tag, StatusLegend } from "@/components/ui";

export const metadata = { title: "Model Comparison" };
type Q = { tab?: string; sport?: string; target?: string; phase?: string; multi?: string };
const TARGETS = { p_home: "Win probability", margin: "Margin", total: "Total" } as const;

export default async function Compare({ searchParams }: { searchParams: Promise<Q> }) {
  const s = await searchParams;
  const tab = s.tab === "backtest" ? "backtest" : "ledger";
  const target = (s.target && s.target in TARGETS ? s.target : "p_home") as keyof typeof TARGETS;
  const problems: Problem[] = [];
  const ex = experiments(problems);
  const to = (o: Partial<Q>) => `/compare?${new URLSearchParams(Object.entries({ ...s, ...o }).filter(([, v]) => v) as [string, string][])}`;
  return (
    <>
      <Header title="Model comparison" note="Competing models on the same thing. Ledger tab: forecasts recorded for the same future events (prospective, hash-chained). Backtest tab: models scored on the same historical test block. Different evidence classes; they are never mixed. Research output, not betting advice." />
      <Problems items={problems} />
      <StatusLegend />
      <ul className="tabs" aria-label="Comparison basis">
        <li><Link href={to({ tab: "ledger" })} aria-current={tab === "ledger" ? "true" : undefined}>Same events (ledger)</Link></li>
        <li><Link href={to({ tab: "backtest" })} aria-current={tab === "backtest" ? "true" : undefined}>Same backtest (leaderboard)</Link></li>
      </ul>
      {tab === "ledger" ? <LedgerTab s={s} target={target} ex={ex} to={to} /> : <BacktestTab s={s} ex={ex} to={to} />}
    </>
  );
}

function LedgerTab({ s, target, ex, to }: { s: Q; target: keyof typeof TARGETS; ex: any[]; to: (o: Partial<Q>) => string }) {
  const l = ledger();
  const now = nowMs();
  const lookup = badgeLookup(ex);
  const byId = new Map(ex.map((e) => [e.id, e]));
  const all = compareEvents(l.forecasts, l.outcomes);
  const sports = [...new Set(all.map((e) => e.sport))].sort();
  const sport = s.sport && sports.includes(s.sport) ? s.sport : sports.includes("nba") ? "nba" : sports[0];
  const multiOnly = s.multi !== "0";
  const rows = all.filter((e) => e.sport === sport && (!multiOnly || e.models.length > 1 || e.models.some((m) => m.alternatives.length)));
  const coverage = modelCoverage(l.forecasts).filter((c) => c.sport === sport);
  return (
    <>
      <div className="toolbar">
        <ul className="tabs" aria-label="Sport">
          {sports.map((x) => <li key={x}><Link href={to({ sport: x })} aria-current={x === sport ? "true" : undefined}>{x}</Link></li>)}
        </ul>
        <ul className="tabs" aria-label="Target">
          {Object.entries(TARGETS).map(([k, v]) => <li key={k}><Link href={to({ target: k })} aria-current={k === target ? "true" : undefined}>{v}</Link></li>)}
        </ul>
        <ul className="tabs" aria-label="Events shown">
          <li><Link href={to({ multi: "1" })} aria-current={multiOnly ? "true" : undefined}>compared events</Link></li>
          <li><Link href={to({ multi: "0" })} aria-current={!multiOnly ? "true" : undefined}>all events</Link></li>
        </ul>
      </div>
      <p className="muted">Label: <Tag tone="info">prospective</Tag> every row below is a ledger record made before the event. Scored events show the recorded result on their forecast page. Nothing here is hypothetical.</p>
      <Section title={`Models recorded for ${sport ?? "no sport"}`} aside="audit status comes from the experiment each record names">
        {coverage.length ? (
          <Table cols={["Model version", "Backtest (experiment)", "Audit status", { h: "Events", num: true }, { h: "Records", num: true }, "First", "Last"]}
            rows={coverage.map((c) => [c.version,
              [...c.experiments].map((id) => <span key={id}><Link href={`/models/${id}`}>{id}</Link>{byId.get(id)?.dataset?.test_period ? <span className="muted"> test {String(byId.get(id).dataset.test_period).split(/[;(]/)[0].trim()}</span> : null} </span>),
              [...c.experiments].flatMap((id) => lookup(id).map((b) => <Badge key={id} b={b.badge} />)),
              int(c.events.size), int(c.records), when(c.first), when(c.last)])}
            caption="Records is not events: one event can carry several vintages (generated at different times) from one model." />
        ) : <Empty expects="artifacts/ledger/forecasts.jsonl">No ledger forecast for this sport.</Empty>}
      </Section>
      <Section title={`${TARGETS[target]}, side by side`} aside={`${rows.length} event(s), largest disagreement first`}>
        {rows.length ? rows.slice(0, 25).map((e) => {
          const st = eventState(e, now);
          const tag = st === "scored" ? <Tag tone="good">result recorded</Tag> : st === "pending" ? <Tag tone="info">not yet started</Tag> : <Tag tone="warn">started, no result yet</Tag>;
          const v = (m: (typeof e.models)[number]) => target === "p_home" ? pct(m.p) : target === "margin" ? `${signed(m.marginMean, 1)} (${fx(m.marginQ05, 0)} to ${fx(m.marginQ95, 0)})` : fx(m.totalMean, 1);
          const spread = target === "margin" ? e.marginSpread : target === "p_home" ? e.pSpread : null;
          return (
            <div key={e.eventId}><h3>{e.description} <span className="muted">· {when(e.start)} · {tag}{spread !== null ? <> · spread {target === "p_home" ? `${(spread * 100).toFixed(1)} points` : `${spread.toFixed(1)} points of margin`}</> : null}</span></h3>
            <Table cols={["Model", target === "margin" ? "Margin mean (q05 to q95)" : TARGETS[target], "Audit status", "Backtest", "Generated"]}
              rows={e.models.flatMap((m) => [[
                <Link key="l" href={`/forecasts/${m.rec.seq}`}>{m.version}</Link>, v(m),
                m.experimentIds.map((id) => lookup(id).map((b) => <Badge key={id} b={b.badge} />)),
                m.experimentIds.map((id) => <Link key={id} href={`/models/${id}`}>{id}</Link>), `${when(m.rec.generated_at)}${m.nVintages > 1 ? ` · ${m.nVintages} vintages` : ""}`,
              ], ...(target === "p_home" ? m.alternatives.map(([k, p]) => [<span key="a" className="muted">↳ alternative: {k}</span>, pct(p), "same forecast record", "", ""]) : [])])}/></div>
          );
        }) : <Empty expects="artifacts/ledger/forecasts.jsonl">{all.length ? "No event in this sport has two or more recorded models or alternatives. Switch to all events to see single-model forecasts." : "The ledger has no game forecast."}</Empty>}
        {rows.length > 25 && <p className="muted">Showing the first 25 of {rows.length}.</p>}
      </Section>
    </>
  );
}

function BacktestTab({ s, ex, to }: { s: Q; ex: any[]; to: (o: Partial<Q>) => string }) {
  const all = boardRows(ex);
  const sports = [...new Set(all.map((r) => r.sport))].sort();
  const rows = boardRows(ex, { sport: s.sport, phase: s.phase });
  const p3 = rows.filter((r) => r.phase3);
  return (
    <>
      <div className="notice warn" role="note"><b>No Phase III result is Validated.</b> {all.filter((r) => r.phase3).length} Phase III experiment(s) are on the leaderboard (BB-E19+, NFL-E22+, MLB-E20+, TEN-E17+, MATH-E25+). Each is the author lab's own run until the independent auditor reviews it; the test-block column flags those whose test seasons are recorded as previously examined. Only an audit record can change that.</div>
      <div className="toolbar">
        <ul className="tabs" aria-label="Sport">
          <li><Link href={to({ sport: "" })} aria-current={!s.sport ? "true" : undefined}>all sports</Link></li>
          {sports.map((x) => <li key={x}><Link href={to({ sport: x })} aria-current={s.sport === x ? "true" : undefined}>{x}</Link></li>)}
        </ul>
        <ul className="tabs" aria-label="Phase">
          {["", "1", "2", "3"].map((p) => <li key={p}><Link href={to({ phase: p })} aria-current={(s.phase ?? "") === p ? "true" : undefined}>{p ? `phase ${p}` : "all phases"}</Link></li>)}
        </ul>
      </div>
      <Facts items={[["comparisons shown", int(rows.length)], ["Phase III shown", int(p3.length)], ["Validated among Phase III", "0"]]} />
      <Section title="Primary against baseline on one test block" aside="delta = primary minus baseline loss; negative favours the primary">
        {rows.length ? (
          <Table cols={["Experiment", "Phase", "Baseline → primary", "Loss", { h: "Delta", num: true }, "95% CI (date-clustered)", { h: "Test n", num: true }, "Audit status", "Author / audit", "Test block", { h: "Variants tried", num: true }]}
            rows={rows.map((r) => [
              <Link key="i" href={`/models/${r.id}`}>{r.id}</Link>, r.phase === null ? "—" : String(r.phase), `${r.baseline} → ${r.primary}`, r.metric,
              signed(r.delta), r.lo !== null && r.hi !== null ? `${signed(r.lo)} to ${signed(r.hi)}` : "—", int(r.n),
              <Badge key="b" b={auditBadge(r.status, r.audited)} />, r.author,
              r.prev ? <Tag key="p" tone="warn">previously examined seasons</Tag> : <span key="p" className="muted">not flagged</span>,
              r.variants === null ? "not recorded" : int(r.variants),
            ])}
            caption="Test block flag is read from the recorded test period and weaknesses. 'Variants tried' is shown only where the experiment records it (meta.n_variants_tried); otherwise it is not recorded, and the comparison should not be read as the best of one." />
        ) : <Empty expects="artifacts/export/leaderboard.json">No experiment matches. Run python -m apex.scoring to export the leaderboard.</Empty>}
      </Section>
    </>
  );
}
