import Link from "next/link";
import { notFound } from "next/navigation";
import { experiments, hypotheses, ledger, manifests, sportExports, sportKey, sportsIndex, sportsNamed, asList, type Problem } from "@/lib/data";
import { bytes, int, when } from "@/lib/format";
import { Bullets, DataTable, Empty, Header, Problems, Section, Table } from "@/components/ui";
import { ExperimentTable, ForecastTable, HypothesisTable, forecastRows } from "@/components/research";

export default async function Sport({ params }: { params: Promise<{ sport: string }> }) {
  const { sport } = await params;
  const problems: Problem[] = [];
  const x = sportExports(problems).find((s) => s.key === sport);
  if (!x && !sportsIndex().includes(sport)) notFound();
  const ex = experiments(problems).filter((e) => sportKey(e.sport) === sport);
  const hy = hypotheses(problems).filter((h) => sportsNamed(h.sport).includes(sport));
  const m = manifests(problems).find((v) => v.sport === sport);
  const l = ledger();
  const fc = forecastRows(l.forecasts.filter((f) => sportKey(f.sport) === sport), l.outcomes);
  const file = `artifacts/export/sports/${sport}.json`;

  return (
    <>
      <Header title={x?.title ?? sport} note={x ? `Lab export as of ${when(x.as_of)}.` : "This lab has not written its dashboard export yet."}>
        {x?.simulator?.kind && <Link href={`/simulate?sport=${sport}`}>Open in Simulation Studio</Link>}
      </Header>
      <Problems items={problems} />

      <Section title="Datasets">
        {x?.datasets?.length ? (
          <Table
            cols={[{ h: "Dataset", wrap: true }, { h: "Source", wrap: true }, { h: "Rows", num: true }, { h: "Coverage", wrap: true }, { h: "Licence", wrap: true }, { h: "Limitations", wrap: true }]}
            rows={x.datasets.map((d: any) => [
              d.name,
              /^https?:\/\//.test(d.url ?? "") ? <a href={d.url} target="_blank" rel="noreferrer noopener">{d.source ?? d.url}</a> : d.source,
              int(d.rows), d.coverage, d.license, asList(d.limitations).join("; ") || null,
            ])}
          />
        ) : <Empty expects={file}>No dataset summary exported.</Empty>}
      </Section>

      {m && (
        <Section title="Download provenance" aside={`${int(m.files)} files · ${bytes(m.bytes)} · latest ${when(m.latest)}`}>
          <details>
            <summary>{m.sources.join(", ")} — licences: {m.licenses.join("; ")}</summary>
            <div><Table cols={["File", "Source", { h: "Size", num: true }, "Fetched", "SHA-256"]}
              rows={m.rows.map((r: any) => [r.path, r.source, bytes(Number(r.bytes) || 0), when(r.fetched_at), <span key="h" className="mono">{String(r.sha256 ?? "").slice(0, 12)}</span>])} /></div>
          </details>
        </Section>
      )}

      <Section title="Lab tables">
        {x?.tables?.length ? <div>{x.tables.map((t: any, i: number) => <DataTable key={i} t={t} />)}</div>
          : <Empty expects={file}>No tables exported.</Empty>}
      </Section>

      <Section title="Experiments"><ExperimentTable rows={ex} empty="No experiment has been saved for this sport." /></Section>

      <div className="split">
        <Section title="Assumptions">{x ? <Bullets value={x.assumptions} /> : <Empty expects={file}>Not yet recorded.</Empty>}</Section>
        <Section title="Limitations">{x ? <Bullets value={x.limitations} /> : <Empty expects={file}>Not yet recorded.</Empty>}</Section>
      </div>

      <Section title="Hypotheses"><HypothesisTable rows={hy} /></Section>
      <Section title="Prospective forecasts">
        {fc.length ? <ForecastTable rows={fc} /> : <Empty expects="artifacts/ledger/forecasts.jsonl">No forecasts recorded for this sport.</Empty>}
      </Section>
    </>
  );
}
