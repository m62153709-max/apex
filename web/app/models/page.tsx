import Link from "next/link";
import { experiments, sportKey, type Problem } from "@/lib/data";
import { Header, Problems, Section, StatusLegend } from "@/components/ui";
import { DeltaForests, ExperimentTable } from "@/components/research";

export const metadata = { title: "Model Laboratory" };

export default async function Models({ searchParams }: { searchParams: Promise<{ sport?: string; status?: string; phase?: string; task?: string }> }) {
  const q = await searchParams;
  const problems: Problem[] = [];
  const all = experiments(problems);
  const rows = all.filter((e) => (!q.sport || sportKey(e.sport) === q.sport) && (!q.status || e.status === q.status) &&
    (!q.phase || String(e.phase ?? 1) === q.phase) && (!q.task || e.task === q.task));
  type Key = "sport" | "status" | "phase" | "task";
  const link = (k: Key, v?: string) => {
    const p = new URLSearchParams(Object.entries({ ...q, [k]: v }).filter(([, x]) => x) as [string, string][]);
    return `/models${p.size ? "?" + p : ""}`;
  };
  const all_ = { sport: "all sports", status: "all statuses", phase: "all phases", task: "all tasks" };
  const uniq = (f: (e: (typeof all)[number]) => string) => [...new Set(all.map(f))].sort();
  const filter = (k: Key, values: string[]) => values.length > 0 && (
    <ul className="tabs" aria-label={`Filter by ${k}`}>
      <li><Link href={link(k)} aria-current={!q[k] ? "true" : undefined}>{all_[k]}</Link></li>
      {values.map((v) => <li key={v}><Link href={link(k, v)} aria-current={q[k] === v ? "true" : undefined}>{k === "phase" ? `phase ${v}` : v}</Link></li>)}
    </ul>
  );
  return (
    <>
      <Header title="Model Laboratory" note="Retrospective backtests: every saved experiment against its baseline. Metrics are recomputed by the central scorer from saved predictions, not supplied by authors." />
      <Problems items={problems} />
      <StatusLegend />
      <div className="filters">
        {filter("sport", uniq((e) => sportKey(e.sport)))}
        {filter("status", uniq((e) => e.status))}
        {filter("phase", uniq((e) => String(e.phase ?? 1)))}
        {filter("task", uniq((e) => String(e.task)))}
      </div>
      <Section title="Experiments" aside={`${rows.length} of ${all.length}`}><ExperimentTable rows={rows} /></Section>
      <Section title="Δ against baseline, test split"><DeltaForests rows={rows} /></Section>
    </>
  );
}
