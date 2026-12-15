/** Upcoming-event rows: a summary line per event, with the full forecast record behind it. */
import Link from "next/link";
import type { IntelItem, badgeLookup } from "@/lib/data";
import { DASH, fx, pct, signed, when, isNum } from "@/lib/format";
import { afterCutoff, gameIdOf, matchIntel, type UpcomingEvent } from "@/lib/upcoming";
import { Badge, Bullets, JsonView, Table } from "./ui";
import { ProbStrip } from "./charts";

const href = (v: unknown) => typeof v === "string" && /^https?:\/\//.test(v);

export function UpcomingList({ events, badges, items, players = {} }: {
  events: UpcomingEvent[]; badges: ReturnType<typeof badgeLookup>; items: IntelItem[]; players?: Record<string, number>;
}) {
  return (
    <div className="events">
      <div className="ev-row ev-head" aria-hidden>
        <span>Start (UTC)</span><span>Event</span><span className="r">P(home)</span><span>Recorded models, 0 to 100%</span>
        <span className="r">Margin</span><span>Named backtest</span><span className="r">Injury items</span>
      </div>
      {events.map((e) => {
        const f = e.latest, d = f.distribution ?? {}, dis = e.disagreement;
        const news = matchIntel(e, items) as IntelItem[];
        const bs = badges(f.experiment_id);
        const nPlayers = players[e.eventId];
        return (
          <details key={e.eventId}>
            <summary className="ev-row">
              <span className="mono">{when(e.start)}</span>
              <span className="ev-name"><b>{f.description}</b><small>{e.sport.toUpperCase()} · {f.model_version} · {f.horizon ?? "horizon unspecified"}</small></span>
              <span className="r ev-p" data-l="P(home)">{pct(d.p_home)}</span>
              <span>{dis ? <><ProbStrip points={dis.points} /><small>{dis.points.length > 1 ? `range ${(dis.spread * 100).toFixed(1)} pts · ${dis.points.length} models` : "one model recorded"}</small></> : DASH}</span>
              <span className="r mono" data-l="margin">{signed(d.margin_mean, 1)}</span>
              <span>{bs.map((b) => <span key={b.id} className="ev-badge"><Badge b={b.badge} /><small>{b.id}{b.known ? "" : " (no saved record)"}</small></span>)}</span>
              <span className="r mono" data-l="injury items">{news.length || DASH}</span>
            </summary>
            <div className="ev-body">
              <dl className="facts">
                {([["generated", when(f.generated_at)], ["information cutoff", when(f.information_cutoff)], ["model version", f.model_version],
                  ["experiment", bs.map((b) => b.known ? <Link key={b.id} href={`/models/${encodeURIComponent(b.id)}`}>{b.id} </Link> : <span key={b.id}>{b.id} </span>)],
                  ["margin 5–95%", isNum(d.margin_q05) && isNum(d.margin_q95) ? `${signed(d.margin_q05, 1)} … ${signed(d.margin_q95, 1)}` : DASH],
                  ["total mean", fx(d.total_mean, 1)], ["record", <Link key="r" href={`/forecasts/${f.seq}`}>#{f.seq}</Link>],
                  ...(nPlayers ? [["player forecasts", <Link key="p" href={`/players?event=${encodeURIComponent(e.eventId)}`}>{nPlayers}</Link>]] : []),
                ] as [string, React.ReactNode][]).map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
              </dl>
              <p className="muted">The badge is the audit status of the backtest the record names. It is the current audit record, which may be newer than the status written in the limitations below, and it says nothing about how accurate this forecast will be.</p>
              <div className="split">
                <div>
                  <h3>Horizon vintages</h3>
                  <Table cols={["Horizon", "Generated", "Info cutoff", "Model", { h: "P(home)", num: true }, { h: "Margin", num: true }]}
                    rows={e.vintages.map((v) => [v.horizon ?? "unspecified", when(v.generated_at), when(v.information_cutoff),
                      <Link key="m" className="mono" href={`/forecasts/${v.seq}`}>{v.model_version}</Link>, pct(v.distribution?.p_home), signed(v.distribution?.margin_mean, 1)])} />
                </div>
                <div>
                  <h3>Model disagreement</h3>
                  {dis && dis.points.length > 1 ? (
                    <Table cols={["Model", "Source", { h: "P(home)", num: true }]}
                      rows={dis.points.map((p) => [<span key="n" className="mono">{p.name}</span>, p.role === "recorded" ? "recorded forecast" : "alternative in factors", pct(p.p)])} />
                  ) : <p className="muted">Only one model&rsquo;s probability is recorded, so disagreement is unknown, not zero.</p>}
                </div>
              </div>
              <h3>Related injury and news items</h3>
              {news.length ? (
                <ul className="news">
                  {news.map((n, i) => (
                    <li key={n.id ?? i}>
                      {n.headline}
                      <small>
                        {n.kind} · credibility {n.credibility} · {n.corroboration} ·{" "}
                        {n.published_at ? `published ${when(n.published_at)}` : `publication time not stated, retrieved ${when(n.retrieved_at)}`} ·{" "}
                        {href(n.url) ? <a href={n.url} rel="noreferrer noopener" target="_blank">{n.source}</a> : n.source}
                        {n.validated_signal === true ? "" : " · not a validated signal"}
                      </small>
                      {afterCutoff(n, f) && <small className="late">{n.published_at ? "Published" : "Retrieved"} after this forecast&rsquo;s information cutoff: not reflected in it.</small>}
                    </li>
                  ))}
                </ul>
              ) : <p className="muted">No intelligence item matched. This does not mean the teams have no injuries.</p>}
              <p className="muted">Items are matched by the export&rsquo;s event id, or without one by sport, start time and team name. A listed item does not mean the forecast used it.</p>
              <div className="split">
                <div><h3>Limitations</h3><Bullets value={f.limitations} /></div>
                <div><h3>Missing information</h3><Bullets value={f.missing_information} /></div>
                <div><h3>Assumptions</h3><Bullets value={f.assumptions} /></div>
                <div><h3>Data completeness</h3><JsonView value={f.data_completeness} /></div>
              </div>
              <p className="muted">Game id <code>{gameIdOf(e.eventId)}</code></p>
            </div>
          </details>
        );
      })}
    </div>
  );
}
