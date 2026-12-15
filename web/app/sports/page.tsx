import Link from "next/link";
import { experiments, manifests, sportExports, sportKey, sportsIndex, type Problem } from "@/lib/data";
import { int, when, DASH } from "@/lib/format";
import { Empty, Header, Problems, Table, Tag } from "@/components/ui";

export const metadata = { title: "Sports Intelligence" };

export default function Sports() {
  const problems: Problem[] = [];
  const sp = sportExports(problems), ex = experiments(problems), mf = manifests(problems), keys = sportsIndex();
  return (
    <>
      <Header title="Sports Intelligence" note="Per-sport datasets, lab tables, assumptions and limitations." />
      <Problems items={problems} />
      {keys.length ? (
        <Table
          cols={["Sport", { h: "Title", wrap: true }, "As of", { h: "Datasets", num: true }, { h: "Experiments", num: true }, { h: "Source files", num: true }, "Simulator"]}
          rows={keys.map((k) => {
            const x = sp.find((s) => s.key === k);
            return [
              <Link key="k" href={`/sports/${k}`}>{k}</Link>, x?.title ?? <span className="muted">export not yet written</span>,
              x ? when(x.as_of) : DASH, x ? int(x.datasets?.length ?? 0) : DASH, int(ex.filter((e) => sportKey(e.sport) === k).length),
              int(mf.find((m) => m.sport === k)?.files),
              x?.simulator?.kind ? <Link key="s" href={`/simulate?sport=${k}`}>{x.simulator.kind}</Link> : <Tag key="s" tone="none">none</Tag>,
            ];
          })}
        />
      ) : <Empty expects="artifacts/export/sports/*.json">No sport has produced outputs yet.</Empty>}
    </>
  );
}
