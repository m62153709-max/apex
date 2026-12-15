import Link from "next/link";
import { ARCHIVE, documents, experiments, hypotheses, mtime, type Problem } from "@/lib/data";
import { int, when } from "@/lib/format";
import { Empty, Header, Problems, Section, StatusLegend, Table, Tag } from "@/components/ui";
import { KINDS, auditSummary, type AuditRow } from "@/lib/audit";
import { HypothesisTable } from "@/components/research";

export const metadata = { title: "Research Archive" };
const docHref = (key: string, f: string) => `/archive/${key}/${f.split("/").map(encodeURIComponent).join("/")}`;

export default function Archive() {
  const problems: Problem[] = [];
  const hy = hypotheses(problems), ex = experiments(problems);
  const closed = [
    ...ex.map((e) => ({ kind: "experiment", id: e.id, sport: e.sport, title: e.title, status: e.status, finding: String(e.interpretation ?? "") })),
    ...hy.map((h) => ({ kind: "hypothesis", id: h.id, sport: h.sport, title: h.title, status: h.status, finding: String(h.finding ?? "") })),
  ].filter((x) => ["Rejected", "Inconclusive", "Data unavailable"].includes(x.status));
  const sum = auditSummary(ex);
  const hyStatus = Object.entries(hy.reduce<Record<string, number>>((m, h) => ({ ...m, [h.status ?? "unstated"]: (m[h.status ?? "unstated"] ?? 0) + 1 }), {}))
    .sort((a, b) => b[1] - a[1]).map(([k, v]) => `${v} ${k.toLowerCase()}`).join(", ");
  const cells = (r: AuditRow) => [r.sport === "all sports" ? <b key="s">all sports</b> : r.sport, int(r.total), int(r.audited), int(r.unaudited), ...KINDS.map((k) => int(r.byKind[k]))];
  return (
    <>
      <Header title="Research Archive" note="Reports, replications, audits, literature and hypotheses as written by the labs. Negative results are kept." />
      <Problems items={problems} />
      <StatusLegend />
      <Section title="Audit status" aside={`${sum.total.audited} of ${sum.total.total} experiments have an audit record`}>
        {sum.total.total ? (
          <>
            {sum.total.unaudited > 0 && <div className="notice warn" role="status"><b>{sum.total.unaudited} experiment(s) are unaudited.</b> Their status is the lab&rsquo;s own claim and is shown as Preliminary until the independent auditor writes a record. No model is Validated without one.</div>}
            <Table cols={["Sport", { h: "Experiments", num: true }, { h: "Audited", num: true }, { h: "Unaudited", num: true }, ...KINDS.map((k) => ({ h: k[0].toUpperCase() + k.slice(1), num: true }))]}
              rows={[cells(sum.total), ...sum.bySport.map(cells)]}
              caption={`Counts by evidence class after applying the audit rule (a status counts as Validated or Replicated only with an audit record). Hypotheses (${hy.length}): ${hyStatus || "none registered"}.`} />
          </>
        ) : <Empty expects="artifacts/export/leaderboard.json, research/experiments/, research/audits/">No experiment has been saved, so there is nothing to audit. Generate the leaderboard with <code>uv run python -m apex.scoring</code>.</Empty>}
      </Section>
      <div className="split">
        {ARCHIVE.map((a) => {
          const docs = documents(a.dir);
          return (
            <Section key={a.key} title={a.title} aside={`${docs.length} file${docs.length === 1 ? "" : "s"}`}>
              {docs.length ? (
                <Table cols={["Document", "Modified"]} rows={docs.map((f) => [<Link key="f" href={docHref(a.key, f)}>{f}</Link>, when(mtime(`${a.dir}/${f}`))])} />
              ) : <Empty expects={`${a.dir}/`}>Nothing filed yet.</Empty>}
            </Section>
          );
        })}
      </div>
      <Section title="Rejected and inconclusive findings" aside={`${closed.length}`}>
        {closed.length ? (
          <Table cols={["ID", "Kind", "Sport", { h: "Title", wrap: true }, "Status", { h: "What was found", wrap: true }]}
            rows={closed.map((c) => [<span key="i" className="mono">{c.id}</span>, c.kind, c.sport, c.title, <Tag key="s">{c.status}</Tag>, c.finding || null])} />
        ) : <Empty expects="research/experiments, research/hypotheses">No rejected or inconclusive findings have been recorded yet.</Empty>}
      </Section>
      <Section title="Hypothesis register" aside={`${hy.length}`}><HypothesisTable rows={hy} /></Section>
    </>
  );
}
