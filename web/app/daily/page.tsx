import { dailyReport, IS_DEMO, nowMs, type Problem } from "@/lib/data";
import { fx, pct, when } from "@/lib/format";
import { DAILY_STALE_HOURS, dailyView, intervalSpan, tooFew } from "@/lib/daily";
import { ageLabel } from "@/lib/compare";
import { Empty, Facts, Header, Problems, Section, Table, Tag } from "@/components/ui";

export const metadata = { title: "Daily NBA Report" };

function Interval({ iv, value }: { iv: unknown; value: unknown }) {
  const s = intervalSpan(iv);
  if (!s) return <span className="muted">interval not available</span>;
  const v = typeof value === "number" ? value : null;
  return (
    <span role="img" aria-label={`interval ${pct(s.lo, 0)} to ${pct(s.hi, 0)}${v !== null ? `, point ${pct(v, 0)}` : ""}`}
      style={{ display: "inline-block", position: "relative", width: 180, height: 10, background: "var(--raise)", border: "1px solid var(--rule-2)", verticalAlign: "middle" }}>
      <span style={{ position: "absolute", left: `${s.lo * 100}%`, width: `${Math.max(1, (s.hi - s.lo) * 100)}%`, top: 0, bottom: 0, background: "var(--s1)", opacity: 0.45 }} />
      {v !== null && <span style={{ position: "absolute", left: `${v * 100}%`, width: 2, top: -2, bottom: -2, background: "var(--fg, currentColor)" }} />}
    </span>
  );
}

const agreeTone = (s: string) => (s === "agree" ? "ok" : s === "disagree" ? "bad" : "warn");

export default function Daily() {
  const problems: Problem[] = [];
  const rep = dailyReport(problems);
  const v = dailyView(rep, nowMs());
  const ds = rep?.data_status ?? {};
  return (
    <>
      <Header title="Daily NBA research forecast report" note={<><Tag tone="info">prospective</Tag> A small number of well-supported NBA forecasts from the ledger, chosen by a conservative documented rule and ranked by information content, never by edge. Research output only: no odds, no wagering, no recommendation. No model here is Validated.</>} />
      <Problems items={problems} />
      {(IS_DEMO || v.synthetic) && <div className="notice warn" role="status"><b>SYNTHETIC DEMONSTRATION DATA - not real forecasts.</b></div>}
      {v.state === "empty" && <Empty expects="artifacts/export/daily_report.json">Run python ops/daily_report.py to write it. Nothing is shown until it exists.</Empty>}
      {v.state === "invalid" && <div className="notice bad" role="alert"><b>Unreadable report.</b> daily_report.json has an unknown status; nothing is shown.</div>}
      {(v.state === "ok" || v.state === "insufficient") && rep && (
        <>
          {v.stale && <div className="notice bad" role="alert"><b>Stale report.</b> Written {v.ageHours === null ? "at an unreadable time" : ageLabel(v.ageHours)}; reports older than {DAILY_STALE_HOURS} hours are treated as stale.</div>}
          {ds.source_paused && <div className="notice bad" role="alert"><b>NBA data source paused.</b> New results, lineups and forecasts are not arriving, so forecasts here may be stale or absent. <span className="muted">{String(ds.source_paused).slice(0, 240)}</span></div>}
          <Facts items={[["report written", when(rep.generated_at)], ["status", v.state === "ok" ? "ok" : "insufficient evidence"], ["forecasts shown", String(v.forecasts.length)],
            ["newest NBA forecast", `${when(ds.newest_nba_forecast_generated_at)} (${fx(ds.newest_nba_forecast_age_hours, 1)} h ago)`],
            ["model frame results through", `${when(ds.model_frame_results_through)} (${fx(ds.model_frame_age_hours, 1)} h old)`],
            ["ledger chain", ds.ledger_chain_ok === false ? "FAILED" : "verified"], ["candidates considered", String(rep.candidates_considered ?? "unknown")]]} />
          {v.state === "insufficient" && (
            <Section title="Insufficient evidence" aside="no forecast met every gate; that is a result, not an error">
              <div className="notice warn" role="status"><b>No forecast is shown today.</b>
                <ul>{v.reasons.map((r, i) => <li key={i}>{r}</li>)}</ul></div>
            </Section>
          )}
          {v.forecasts.map((f: any, i: number) => {
            const p = f.probability ?? {}, ag = f.model_agreement ?? {}, ev = f.evidence ?? {}, c = f.context ?? {}, fr = f.freshness ?? {}, cal = f.calibration ?? {};
            const dist = Object.entries(f.distributions_if_plays ?? {}) as [string, any][];
            return (
              <Section key={f.event_id ?? i} title={`${i + 1}. ${f.description ?? f.event_id}`} aside={<><Tag tone="info">{f.kind}</Tag> tip {when(f.event_start)}</>}>
                <p><b>Expected outcome.</b> {f.expected_outcome}</p>
                <p><b>{p.target}</b> ({p.primary_model}): {pct(p.value, 1)} <Interval iv={p.interval95_approx} value={p.value} /> <span className="muted">approx. interval {pct(p.interval95_approx?.[0], 0)} to {pct(p.interval95_approx?.[1], 0)}; {p.interval_basis}</span></p>
                {f.margin && <p><b>Margin</b> {fx(f.margin.mean, 1)}, 90% interval {fx(f.margin.q05, 1)} to {fx(f.margin.q95, 1)}.</p>}
                {dist.length > 0 && (
                  <Table cols={["If he plays", { h: "Mean", num: true }, { h: "5%", num: true }, { h: "25%", num: true }, { h: "Median", num: true }, { h: "75%", num: true }, { h: "95%", num: true }]}
                    rows={dist.map(([k, q]) => [k, fx(q.mean, 1), fx(q.q05, 1), fx(q.q25, 1), fx(q.q50, 1), fx(q.q75, 1), fx(q.q95, 1)])} caption={`Quantiles from ${f.distribution_model}; conditional on playing.`} />
                )}
                <Facts items={[
                  ["model agreement", <><Tag tone={agreeTone(ag.status)}>{ag.status}</Tag> v2.1 {pct(ag["nba-v2.1"], 1)}, v3.0 shadow {pct(ag["nba-v3.0-shadow"], 1)}, benchmark {pct(ag.benchmark, 1)} ({ag.benchmark_source}); spread {fx(ag.spread, 3)}</>],
                  ["evidence", ev.summary ?? "none recorded"],
                  ["context", `injury status ${c.injury_status ?? "unknown"}; report retrieved ${when(c.report_retrieved_at)} (${fx(c.report_hours_before_tip, 1)} h before tip); teammates out, new vacated minutes ${c.teammates_out_new_vacated_minutes ?? "n/a"}; projected minutes ${c.projected_minutes ?? "n/a"}`],
                  ["freshness", `report ${fx(fr.report_age_hours_now, 1)} h old now; model frame results through ${when(fr.model_frame_results_through)} (${fx(fr.model_frame_age_hours, 1)} h old); forecast written ${when(fr.forecast_generated_at)}`],
                  ["data completeness", fr.data_completeness ?? "not recorded"],
                  ["historical calibration", cal.ece == null ? "none audited for this target" : `${cal.source}: ECE ${fx(cal.ece, 4)} (Phase II ${fx(cal.ece_phase2, 4)}). ${cal.note ?? ""}`],
                  ["prospective, comparable forecasts", <ul key="p" style={{ margin: 0, paddingLeft: 18 }}>{(f.prospective ?? []).map((x: any, j: number) => <li key={j}>{x.language}{tooFew(x.n_scored, rep.selection_rule?.too_few_to_judge_below) && x.n_scored > 0 ? " Too few to judge." : ""}</li>)}</ul>],
                  ["known limitations", (f.limitations ?? []).join("; ")],
                ]} />
              </Section>
            );
          })}
          <Section title="Selection rule" aside="conservative; the number shown is whatever passes">
            <ul>{(rep.selection_rule?.text ?? []).map((t: string, i: number) => <li key={i}>{t}</li>)}</ul>
            {Object.keys(rep.excluded_by_reason ?? {}).length > 0 && (
              <Table cols={["Excluded because", { h: "Count", num: true }]} rows={Object.entries(rep.excluded_by_reason).map(([r, n]) => [r, String(n)])} />
            )}
            <ul>{(rep.limitations ?? []).map((t: string, i: number) => <li key={i} className="muted">{t}</li>)}</ul>
            <p className="muted">{rep.disclaimer}</p>
          </Section>
        </>
      )}
    </>
  );
}
