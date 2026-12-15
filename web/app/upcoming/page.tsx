import Link from "next/link";
import { badgeLookup, experiments, intelItems, ledger, type Problem, nowMs } from "@/lib/data";
import { int, when } from "@/lib/format";
import { gameIdOf, groupUpcoming, isPlayer, latestPlayers } from "@/lib/upcoming";
import { Empty, Facts, Header, Problems, Section } from "@/components/ui";
import { UpcomingList } from "@/components/upcoming";

export const metadata = { title: "Upcoming" };

export default async function Upcoming({ searchParams }: { searchParams: Promise<{ sport?: string; q?: string }> }) {
  const s = await searchParams;
  const problems: Problem[] = [];
  const l = ledger();
  const now = nowMs();
  const all = groupUpcoming(l.forecasts, l.outcomes, now);
  const needle = (s.q ?? "").trim().toLowerCase();
  const rows = all.filter((e) => (!s.sport || e.sport === s.sport) && (!needle || String(e.latest.description).toLowerCase().includes(needle)));
  const players: Record<string, number> = {};
  for (const p of latestPlayers(l.forecasts)) players[gameIdOf(p.event_id)] = (players[gameIdOf(p.event_id)] ?? 0) + 1;
  const done = new Set(l.outcomes.map((o) => o.event_id));
  const started = new Set(l.forecasts.filter((f) => !isPlayer(f) && !done.has(f.event_id) && !(Date.parse(f.event_start) > now)).map((f) => f.event_id)).size;
  const sports = [...new Set(all.map((e) => e.sport))].sort();
  const to = (sport?: string) => `/upcoming?${new URLSearchParams({ ...(sport && { sport }), ...(s.q && { q: s.q }) })}`;
  return (
    <>
      <Header title="Upcoming events" note="Forecasts recorded in the append-only ledger for events that have not started. Open an event for its vintages, model disagreement, injury items and limitations. Research output, not betting advice." />
      <Problems items={problems} />
      <Facts items={[
        ["upcoming events", int(all.length)],
        ["next start", all[0] ? when(all[0].start) : null],
        ["newest forecast", all.length ? when(all.map((e) => e.latest.generated_at).sort().at(-1)) : null],
        ["started, awaiting result", int(started)],
      ]} />
      <div className="toolbar">
        <ul className="tabs" aria-label="Filter by sport">
          <li><Link href={to()} aria-current={!s.sport ? "true" : undefined}>all sports</Link></li>
          {sports.map((x) => <li key={x}><Link href={to(x)} aria-current={s.sport === x ? "true" : undefined}>{x} {all.filter((e) => e.sport === x).length}</Link></li>)}
        </ul>
        <form role="search">
          {s.sport && <input type="hidden" name="sport" value={s.sport} />}
          <input type="search" name="q" defaultValue={s.q} placeholder="Team name, then Enter" aria-label="Search events by team" />
        </form>
      </div>
      <Section title="Events" aside={`${rows.length} of ${all.length}`}>
        {rows.length ? <UpcomingList events={rows} badges={badgeLookup(experiments(problems))} items={intelItems(problems)} players={players} />
          : <Empty expects="artifacts/ledger/forecasts.jsonl">{all.length ? "No upcoming event matches this filter." : "No forecast is recorded for an event that has not started. Run the daily cycle to record new ones."}</Empty>}
      </Section>
    </>
  );
}
