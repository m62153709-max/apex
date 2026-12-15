import Link from "next/link";
import { notFound } from "next/navigation";
import { badgeLookup, experiments, ledger } from "@/lib/data";
import { fx, signed, when } from "@/lib/format";
import { Badge, Bullets, Facts, Header, JsonView, Section, Tag } from "@/components/ui";
import { STATE_TAG, forecastRows } from "@/components/research";

export default async function Forecast({ params }: { params: Promise<{ seq: string }> }) {
  const seq = Number((await params).seq);
  const l = ledger();
  const r = forecastRows(l.forecasts, l.outcomes).find((x) => x.f.seq === seq);
  if (!r) notFound();
  const { f, o, s } = r;
  const c = l.forecastChain!;
  const ex = experiments();
  const audit = badgeLookup(ex)(f.experiment_id);
  const named = ex.filter((e) => audit.some((a) => a.id === e.id));
  return (
    <>
      <Header title={String(f.description)} note={<><Link href="/forecasts">Forecast Performance</Link> · ledger record {f.seq} · {STATE_TAG[r.state]}</>} />
      {!c.ok && c.brokenAt! <= f.seq && <div className="notice bad" role="alert">The hash chain is broken at or before this record.</div>}
      <Facts items={[
        ["event start", when(f.event_start)], ["generated", when(f.generated_at)], ["information cutoff", when(f.information_cutoff)],
        ["model", f.model_version], ["experiment", <Link key="e" href={`/models/${encodeURIComponent(f.experiment_id)}`}>{f.experiment_id}</Link>],
        ["log loss", fx(s.logLoss)], ["margin error", signed(s.marginError, 1)],
      ]} />
      <Section title="Model status and limits" aside="what this forecast does not claim">
        <p className="muted"><Tag tone="info">prospective</Tag> This record was written before the event; it is a research forecast, not a validated one unless the audit below says so.</p>
        <Facts items={[["audit status", <>{audit.map((a) => <Badge key={a.id} b={a.badge} />)}</>], ["backtest", named.length ? named.map((e) => `${e.id}: ${e.dataset?.test_period ?? "test period not recorded"}`).join("; ") : "no experiment record found"]]} />
        <div className="split">
          <div><h3>Limitations</h3><Bullets value={f.limitations} /></div>
          <div><h3>Assumptions</h3><Bullets value={f.assumptions} /></div>
        </div>
      </Section>
      <div className="split">
        <Section title="Forecast distribution"><JsonView value={f.distribution} /></Section>
        <Section title="Outcome">
          {o ? <><JsonView value={o.outcome} /><p className="muted">Source: {String(o.source)} · recorded {when(o.recorded_at)}</p></> : <p className="muted">No outcome recorded. This forecast is unscored.</p>}
        </Section>
        <Section title="Data completeness"><JsonView value={f.data_completeness} /></Section>
        <Section title="Factors"><JsonView value={f.factors} /></Section>
        <Section title="Assumptions"><Bullets value={f.assumptions} /></Section>
        <Section title="Missing information"><Bullets value={f.missing_information} /></Section>
        <Section title="Limitations"><Bullets value={f.limitations} /></Section>
      </div>
      <Section title="Record hash"><p className="mono prose">{f.hash}<br /><span className="muted">previous {f.prev_hash}</span></p></Section>
    </>
  );
}
