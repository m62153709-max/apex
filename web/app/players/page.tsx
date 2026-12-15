import Link from "next/link";
import { badgeLookup, experiments, ledger, type Problem, nowMs } from "@/lib/data";
import { fx, int, pct, when, DASH } from "@/lib/format";
import { QUANTILES, gameIdOf, groupUpcoming, latestPlayers, statsOf } from "@/lib/upcoming";
import { Badge, Bullets, Empty, Facts, Header, Problems, Section, Table } from "@/components/ui";
import { QuantileBox, QuantileCdf, type Quantiles } from "@/components/charts";

export const metadata = { title: "Player Distributions" };
const LIMIT = 200;
type Query = { q?: string; sport?: string; stat?: string; event?: string; past?: string; seq?: string };

export default async function Players({ searchParams }: { searchParams: Promise<Query> }) {
  const s = await searchParams;
  const problems: Problem[] = [];
  const l = ledger();
  const now = nowMs();
  const all = latestPlayers(l.forecasts);
  const badges = badgeLookup(experiments(problems));
  const games = new Map(groupUpcoming(l.forecasts, l.outcomes, now).map((e) => [e.eventId, e.latest.description]));
  for (const f of l.forecasts) if (f.kind !== "player" && !games.has(f.event_id)) games.set(f.event_id, f.description);

  const sports = [...new Set(all.map((p) => String(p.sport).toLowerCase()))].sort();
  const sport = s.sport && sports.includes(s.sport) ? s.sport : undefined;
  const inSport = all.filter((p) => !sport || String(p.sport).toLowerCase() === sport);
  const stats = [...new Set(inSport.flatMap((p) => statsOf(p.distribution)))].sort();
  const stat = s.stat && stats.includes(s.stat) ? s.stat : ["pts", "rec_yds", "rush_yds", "pass_yds"].find((x) => stats.includes(x)) ?? stats[0];
  const needle = (s.q ?? "").trim().toLowerCase();
  const rows = inSport
    .filter((p) => (s.past === "1" || Date.parse(p.event_start) > now) && (!s.event || gameIdOf(p.event_id) === s.event) &&
      (!needle || `${p.description} ${games.get(gameIdOf(p.event_id)) ?? ""}`.toLowerCase().includes(needle)))
    .sort((a, b) => (b.distribution?.[stat!]?.mean ?? -1) - (a.distribution?.[stat!]?.mean ?? -1));
  const chosen = all.find((p) => String(p.seq) === s.seq) ?? rows[0];
  const to = (patch: Query) => `/players?${new URLSearchParams(Object.entries({ ...s, ...patch }).filter(([, v]) => v) as [string, string][])}`;
  const tabs = (label: string, items: [string, string, boolean][]) => (
    <ul className="tabs" aria-label={label}>{items.map(([t, href, on]) => <li key={t}><Link href={href} aria-current={on ? "true" : undefined} scroll={false}>{t}</Link></li>)}</ul>
  );
  const chosenStats = chosen ? statsOf(chosen.distribution) : [];

  return (
    <>
      <Header title="Player Distributions" note="Recorded pre-event distributions of player performance: probability of playing and quantiles per statistic. Latest vintage per player and model version." />
      <Problems items={problems} />
      {!all.length ? (
        <Empty expects='artifacts/ledger/forecasts.jsonl (records with kind "player")'>No player forecast has been recorded yet. This page fills when a lab&rsquo;s prospective plugin records player distributions.</Empty>
      ) : (
        <>
          <div className="toolbar">
            {tabs("Sport", [["all sports", to({ sport: "", seq: "" }), !sport], ...sports.map((x) => [x, to({ sport: x, stat: "", seq: "" }), sport === x] as [string, string, boolean])])}
            {tabs("Statistic", stats.map((x) => [x, to({ stat: x }), x === stat]))}
            {tabs("Events", [["upcoming", to({ past: "" }), s.past !== "1"], ["include started", to({ past: "1" }), s.past === "1"]])}
            <form role="search">
              {(["sport", "stat", "event", "past"] as const).map((k) => s[k] && <input key={k} type="hidden" name={k} value={s[k]} />)}
              <input type="search" name="q" defaultValue={s.q} placeholder="Player or team, then Enter" aria-label="Search players" />
            </form>
            {s.event && <Link href={to({ event: "" })}>clear event filter</Link>}
          </div>

          {chosen && (
            <Section title={chosen.description} aside={`record #${chosen.seq}`} id="player">
              <Facts items={[
                ["game", games.get(gameIdOf(chosen.event_id)) ?? gameIdOf(chosen.event_id)], ["start", when(chosen.event_start)],
                ["P(plays)", pct(chosen.distribution?.p_play)], ["model version", chosen.model_version],
                ["generated", when(chosen.generated_at)], ["information cutoff", when(chosen.information_cutoff)],
                ["named backtest", <span key="b">{badges(chosen.experiment_id).map((b) => <span key={b.id}><Badge b={b.badge} /> <span className="muted">{b.id}</span> </span>)}</span>],
              ]} />
              <div className="split">
                <div>
                  <h3>All statistics <span className="muted">· line 5–95%, bar 10–90%, box 25–75%, tick median, orange dot mean</span></h3>
                  {chosenStats.map((k) => <QuantileBox key={k} stat={k} q={chosen.distribution[k] as Quantiles} />)}
                  {!chosenStats.length && <p className="muted">This record has no quantiles.</p>}
                </div>
                <div>
                  {stat && chosenStats.includes(stat) && (
                    <>
                      <h3>{stat}: cumulative distribution</h3>
                      <QuantileCdf stat={stat} points={QUANTILES.flatMap(([k, level]) => typeof chosen.distribution[stat][k] === "number" ? [{ level, value: chosen.distribution[stat][k] }] : [])} />
                    </>
                  )}
                </div>
              </div>
              <div className="split">
                <div><h3>Assumptions (states whether values assume the player appears)</h3><Bullets value={chosen.assumptions} /></div>
                <div><h3>Limitations</h3><Bullets value={chosen.limitations} /></div>
                <div><h3>Missing information</h3><Bullets value={chosen.missing_information} /></div>
              </div>
            </Section>
          )}

          <Section title={`Players by mean ${stat ?? ""}`} aside={`${Math.min(rows.length, LIMIT)} of ${rows.length}`}>
            {rows.length ? (
              <Table
                cols={["Player", { h: "Game", wrap: true }, "Start", { h: "P(plays)", num: true }, { h: "Mean", num: true },
                  { h: "5%", num: true }, { h: "25%", num: true }, { h: "Median", num: true }, { h: "75%", num: true }, { h: "95%", num: true }, "Model", "Named backtest"]}
                rows={rows.slice(0, LIMIT).map((p) => {
                  const q = p.distribution?.[stat!] ?? {};
                  return [
                    <Link key="p" href={to({ seq: String(p.seq) }) + "#player"} aria-current={p === chosen ? "true" : undefined}>{p.description}</Link>,
                    games.get(gameIdOf(p.event_id)) ?? <span className="mono">{gameIdOf(p.event_id)}</span>, when(p.event_start), pct(p.distribution?.p_play),
                    fx(q.mean, 1), fx(q.q05, 1), fx(q.q25, 1), fx(q.q50, 1), fx(q.q75, 1), fx(q.q95, 1),
                    <span key="m" className="mono">{p.model_version}</span>,
                    <span key="b">{badges(p.experiment_id).map((b) => <Badge key={b.id} b={b.badge} />)}</span>,
                  ];
                })}
                caption={`${int(rows.length)} rows match; the first ${LIMIT} by mean are shown, so search to reach others. ${DASH} means the record has no ${stat ?? "such"} distribution.`}
              />
            ) : <Empty>No player forecast matches this filter.</Empty>}
          </Section>
        </>
      )}
    </>
  );
}
