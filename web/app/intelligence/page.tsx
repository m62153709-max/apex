import { experiments, hypotheses, json, mtime, type Problem } from "@/lib/data";
import { show, when } from "@/lib/format";
import { DataTable, Empty, Header, JsonView, Problems, Section } from "@/components/ui";
import { ExperimentTable, HypothesisTable } from "@/components/research";

export const metadata = { title: "Intelligence Feed" };
const FILE = "artifacts/export/intelligence.json";
const DATE_KEYS = ["published_at", "retrieved_at", "timestamp", "observed_at", "date", "time", "as_of"];
const TITLE_KEYS = ["title", "headline", "summary", "signal", "name", "description"];
const FEED_KEYS = ["items", "feed", "signals", "events"];
const isRecords = (v: unknown): v is Record<string, unknown>[] => Array.isArray(v) && v.length > 0 && v.every((x) => x && typeof x === "object" && !Array.isArray(x));

export default function Intelligence() {
  const problems: Problem[] = [];
  const data = json<any>(FILE, problems);
  const isInt = (s: string) => /^INT[-_]/i.test(s);
  const ex = experiments(problems).filter((e) => isInt(e.id));
  const hy = hypotheses(problems).filter((h) => isInt(h.id));
  const feedKey = Array.isArray(data) ? null : FEED_KEYS.find((k) => isRecords(data?.[k]));
  const feed: Record<string, unknown>[] = isRecords(data) ? data : feedKey ? data[feedKey] : [];
  const stamp = (r: Record<string, unknown>) => String(DATE_KEYS.map((k) => r[k]).find(Boolean) ?? "");
  const sorted = [...feed].sort((a, b) => stamp(b).localeCompare(stamp(a)));
  const tables: any[] = Array.isArray(data?.tables) ? data.tables : [];
  const rest = data && !Array.isArray(data) ? Object.fromEntries(Object.entries(data).filter(([k]) => k !== feedKey && k !== "tables")) : null;

  return (
    <>
      <Header title="Intelligence Feed" note="Timestamped public information the intelligence lab has collected and tested. An item appearing here does not mean it improves forecasts; that is decided by the INT experiments below." />
      <Problems items={problems} />
      {data === null ? (
        <Section title="Feed"><Empty expects={FILE}>The intelligence lab has not exported anything yet.</Empty></Section>
      ) : (
        <>
          {sorted.length > 0 && (
            <Section title="Items" aside={`${sorted.length} · newest first · file updated ${when(mtime(FILE))}`}>
              {sorted.slice(0, 200).map((r, i) => {
                const tk = TITLE_KEYS.find((k) => typeof r[k] === "string");
                return (
                  <details key={i}>
                    <summary><span className="mono muted">{when(stamp(r) || null)}</span> &nbsp; {tk ? String(r[tk]) : show(r).slice(0, 160)}{r.validated_signal === false && <span className="muted"> · not a validated signal</span>}</summary>
                    <div><JsonView value={r} /></div>
                  </details>
                );
              })}
              {sorted.length > 200 && <p className="muted">Showing the newest 200 of {sorted.length}.</p>}
            </Section>
          )}
          {tables.length > 0 && <Section title="Tables">{tables.map((t, i) => <DataTable key={i} t={t} />)}</Section>}
          {rest && Object.keys(rest).length > 0 && <Section title="Export detail" aside={FILE}><JsonView value={rest} /></Section>}
        </>
      )}
      <Section title="Intelligence experiments"><ExperimentTable rows={ex} empty="No INT experiment has been saved yet." /></Section>
      <Section title="Intelligence hypotheses"><HypothesisTable rows={hy} /></Section>
    </>
  );
}
