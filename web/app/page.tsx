import Link from "next/link";
import { badgeLookup, intelItems, experiments, hypotheses, ledger, list, manifests, mtime, sportExports, sportKey, sportsIndex, sportsNamed, type Problem, nowMs } from "@/lib/data";
import { bytes, int, verdict, when, DASH } from "@/lib/format";
import { Empty, Facts, Header, Problems, Section, Table, Tag } from "@/components/ui";
import { DeltaForests, forecastRows } from "@/components/research";
import { UpcomingList } from "@/components/upcoming";
import { groupUpcoming, isPlayer } from "@/lib/upcoming";

export default function CommandCenter() {
  const problems: Problem[] = [];
  const ex = experiments(problems), hy = hypotheses(problems), sp = sportExports(problems), mf = manifests(problems);
  const l = ledger();
  const all = forecastRows(l.forecasts, l.outcomes);
  const fc = all.filter((r) => !isPlayer(r.f));
  const up = groupUpcoming(l.forecasts, l.outcomes, nowMs());
  const badges = badgeLookup(ex);
  const sports = sportsIndex();
  const audited = ex.filter((e) => e.audit);
  const closed = [...ex, ...hy].filter((e) => e.status === "Rejected" || e.status === "Inconclusive").length;
  const recent = [["research/reports", "reports"], ["research/audits", "audits"], ["research/replications", "replications"], ["research/literature", "literature"], ["research/hypotheses", "hypotheses"]]
    .flatMap(([dir, key]) => list(dir, [".md", ".json"]).map((f) => ({ key, f, at: mtime(`${dir}/${f}`) })))
    .sort((a, b) => (b.at?.getTime() ?? 0) - (a.at?.getTime() ?? 0)).slice(0, 8);
  const broken = [l.forecastChain, l.outcomeChain].some((c) => c && !c.ok);

  return (
    <>
      <Header title="Command Center" note="State of the research programme, read directly from saved outputs. Completed work only; a status of Validated or Replicated is set by the independent auditor alone." />
      <Problems items={problems} />
      {broken && <div className="notice bad" role="alert"><b>Ledger hash chain broken.</b> See <Link href="/forecasts">Forecast Performance</Link>.</div>}
      <Facts items={[
        ["experiments saved", int(ex.length)],
        ["with test scores", int(ex.filter((e) => e.scores?.test).length)],
        ["audit records", int(audited.length)],
        ["validated", int(ex.filter((e) => e.status === "Validated" && e.audit).length)],
        ["replicated", int(ex.filter((e) => e.status === "Replicated" && e.audit).length)],
        ["hypotheses", int(hy.length)],
        ["rejected or inconclusive", int(closed)],
        ["game forecasts", int(fc.length)],
        ["player forecasts", int(all.length - fc.length)],
        ["upcoming events", int(up.length)],
        ["games scored", int(fc.filter((r) => r.state === "scored").length)],
      ]} />

      <Section title="Upcoming events" aside={<Link href="/upcoming">all {up.length} upcoming events</Link>}>
        {up.length ? <UpcomingList events={up.slice(0, 6)} badges={badges} items={intelItems(problems)} />
          : <Empty expects="artifacts/ledger/forecasts.jsonl">No forecast is recorded for an event that has not started.</Empty>}
      </Section>

      <Section title="Coverage by sport">
        {sports.length ? (
          <Table
            cols={["Sport", { h: "Experiments", num: true }, { h: "Beat baseline", num: true }, { h: "Not distinct", num: true }, { h: "Worse", num: true },
              { h: "Hypotheses", num: true }, { h: "Source files", num: true }, { h: "Volume", num: true }, { h: "Forecasts", num: true }, "Sport export"]}
            rows={sports.map((s) => {
              const es = ex.filter((e) => sportKey(e.sport) === s);
              const count = (t: string) => int(es.filter((e) => verdict(e.delta_test).tone === t).length);
              const m = mf.find((x) => x.sport === s), x = sp.find((v) => v.key === s);
              return [
                <Link key="s" href={`/sports/${s}`}>{s}</Link>, int(es.length), count("good"), count("flat"), count("bad"),
                int(hy.filter((h) => sportsNamed(h.sport).includes(s)).length),
                m ? int(m.files) : DASH, m ? bytes(m.bytes) : DASH, int(fc.filter((r) => sportKey(r.f.sport) === s).length),
                x ? <Tag key="x" tone="good">as of {when(x.as_of)}</Tag> : <Tag key="x" tone="none">not exported</Tag>,
              ];
            })}
            caption="Baseline columns count experiments by whether the test-split 95% CI of Δ (by date, and by week where computed) excludes zero. An audit is still required before any result is established. Cross-sport hypotheses count under every sport they name."
          />
        ) : <Empty expects="data/manifests, research/, artifacts/">No research outputs exist yet.</Empty>}
      </Section>

      <Section title="Primary model against baseline, test split" aside={<Link href="/models">Model Laboratory</Link>}>
        <DeltaForests rows={ex} />
      </Section>

      <Section title="Latest research documents" aside={<Link href="/archive">Research Archive</Link>}>
        {recent.length ? (
          <Table cols={["Modified", "Collection", "Document"]} rows={recent.map((r) => [
            when(r.at), r.key, <Link key="d" href={`/archive/${r.key}/${r.f.split("/").map(encodeURIComponent).join("/")}`}>{r.f}</Link>,
          ])} />
        ) : <Empty expects="research/{reports,audits,literature,hypotheses}">No documents yet.</Empty>}
      </Section>
    </>
  );
}
