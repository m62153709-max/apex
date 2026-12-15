import Link from "next/link";
import { sportExports, type Problem } from "@/lib/data";
import { Empty, Header, Problems } from "@/components/ui";
import Studio from "./Studio";

export const metadata = { title: "Simulation Studio" };

export default async function Simulate({ searchParams }: { searchParams: Promise<{ sport?: string }> }) {
  const problems: Problem[] = [];
  const all = sportExports(problems).filter((s) => s.simulator?.kind);
  const q = (await searchParams).sport;
  const cur = all.find((s) => s.key === q) ?? all[0];
  return (
    <>
      <Header title="Simulation Studio" note="Change conditions and see how a lab's exported model responds. Outputs are what the model implies under your inputs, not forecasts and not evidence.">
        <p className="scenario-flag">◇ HYPOTHETICAL SCENARIO</p>
      </Header>
      <Problems items={problems} />
      {!cur ? (
        <Empty expects="artifacts/export/sports/*.json → simulator">No lab has exported a simulator yet, so there is nothing to simulate.</Empty>
      ) : (
        <>
          <ul className="tabs" aria-label="Simulator">
            {all.map((s) => <li key={s.key}><Link href={`/simulate?sport=${s.key}`} aria-current={s.key === cur.key ? "true" : undefined}>{s.key} · {s.simulator.kind}</Link></li>)}
          </ul>
          <p className="muted">Parameters from <code>artifacts/export/sports/{cur.key}.json</code>{cur.as_of ? `, as of ${cur.as_of}` : ""}.</p>
          <Studio key={cur.key} sim={cur.simulator} />
        </>
      )}
    </>
  );
}
