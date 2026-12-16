import { health, ledger, ops, type Problem, nowMs } from "@/lib/data";
import { int, when } from "@/lib/format";
import { ageLabel, healthView, pausedLabs } from "@/lib/compare";
import { STALE_HOURS, ageHours, isStale } from "@/lib/upcoming";
import { Empty, Facts, Header, Problems, Section, Table, Tag } from "@/components/ui";

export const metadata = { title: "Operations" };

export default function Operations() {
  const problems: Problem[] = [];
  const o = ops(problems);
  const l = ledger();
  const now = nowMs();
  const age = ageHours(o?.finished, now);
  const labs = Object.entries(o?.labs ?? {});
  const errors = labs.flatMap(([lab, v]) => (Array.isArray(v?.errors) ? v.errors : []).map((e: string) => ({ lab, e })));
  const paused = pausedLabs(o?.labs);
  const hv = healthView(health(problems), now);
  const newest = l.forecasts.map((f) => String(f.generated_at)).sort().at(-1);
  return (
    <>
      <Header title="Operations" note="Status of the last daily prospective cycle (python -m apex.daily), as it reported itself. This page reads files only; it cannot tell whether a scheduler is installed." />
      <Problems items={problems} />
      <Health hv={hv} />
      {!o ? (
        <Empty expects="artifacts/export/ops.json">No cycle has reported. Forecasts, outcomes and scores on this terminal may be out of date.</Empty>
      ) : (
        <>
          {isStale(o.finished, now) && (
            <div className="notice bad" role="alert"><b>Stale data.</b> The last cycle finished {age === null ? "at an unreadable time" : `${age.toFixed(1)} hours ago`}; anything older than {STALE_HOURS} hours is treated as stale. Upcoming forecasts may miss recent results and news.</div>
          )}
          {errors.length > 0 && <div className="notice bad" role="alert"><b>{errors.length} error(s)</b> in the last cycle; see below.</div>}
          {paused.map((x) => <div key={x.lab} className="notice warn"><b>Paused (policy): {x.lab}.</b> {x.reason} Not an error.</div>)}
          {!labs.length && <div className="notice warn">The last cycle ran no lab plugin, so it recorded no new forecasts.</div>}
          <Facts items={[
            ["started", when(o.started)], ["finished", when(o.finished)], ["age (hours)", age === null ? null : age.toFixed(1)],
            ["ledger records at finish", int(o.ledger_records)], ["ledger records now", int(l.forecasts.length)], ["newest forecast", when(newest)],
          ]} />
          <Section title="Lab plugins">
            {labs.length ? (
              <Table cols={["Lab", { h: "Offered", num: true }, { h: "New", num: true }, { h: "Refused", num: true }, { h: "Outcomes", num: true }, "State"]}
                rows={labs.map(([lab, v]) => [lab, int(v?.offered), int(v?.new), int(v?.refused), int(v?.outcomes),
                  v?.errors?.length ? <Tag key="s" tone="bad">{v.errors.length} error(s)</Tag> : v?.paused ? <Tag key="s" tone="info">paused (policy): {String(v.paused)}</Tag> : <Tag key="s" tone="good">no error</Tag>])}
                caption="Refused: the event had already started or the record was incomplete. Offered minus new and refused were already in the ledger." />
            ) : <p className="muted">No plugin reported.</p>}
          </Section>
          {errors.length > 0 && (
            <Section title="Errors">
              {errors.map((x, i) => <details key={i}><summary>{x.lab}: {x.e.trim().split("\n").at(-1)}</summary><div><pre className="trace">{x.e}</pre></div></details>)}
            </Section>
          )}
        </>
      )}
    </>
  );
}

function Health({ hv }: { hv: ReturnType<typeof healthView> }) {
  if (!hv.present) return <Section title="Scheduler health"><Empty expects="artifacts/export/health.json">No health report exists, so the last successful refresh is unknown. Run python -m ops.health.</Empty></Section>;
  const stale = <Tag tone="bad">stale</Tag>;
  return (
    <Section title="Scheduler health and data refresh" aside={<>report written {when(hv.fileAgeHours === null ? null : new Date(nowMs() - hv.fileAgeHours * 3_600_000))} · {ageLabel(hv.fileAgeHours)}</>}>
      {hv.fileStale && <div className="notice bad" role="alert"><b>Stale health report.</b> It was written {ageLabel(hv.fileAgeHours)}; treat every status below as out of date.</div>}
      {hv.lastSuccess.finished === null
        ? <div className="notice bad" role="alert"><b>No successful cycle is recorded.</b></div>
        : hv.lastSuccess.stale && <div className="notice bad" role="alert"><b>Last successful cycle is stale</b> ({ageLabel(hv.lastSuccess.ageHours)}).</div>}
      {hv.lastCycleOk === false && <div className="notice bad" role="alert">The most recent cycle did not finish cleanly; the last successful one is shown.</div>}
      {hv.warnings.map((w, i) => <div key={i} className="notice warn" role="alert"><b>Warning.</b> {w}</div>)}
      <Facts items={[
        ["last successful cycle", <>{when(hv.lastSuccess.finished)} {hv.lastSuccess.stale && stale}</>],
        ["cycle age", ageLabel(hv.lastSuccess.ageHours)], ["ledger records then", int(hv.lastSuccess.records)],
        ["most recent source refresh", hv.mostRecentRefresh ? `${when(hv.mostRecentRefresh.at)}` : null],
        ["scheduler", hv.state], ["next slot", hv.nextSlot ? <>{when(hv.nextSlot)} {hv.nextSlotPassed && <Tag tone="warn">passed, not yet run</Tag>}</> : null],
      ]} />
      {hv.slots.length > 0 && <p className="muted">Daily slots (local time): {hv.slots.join(", ")}. Scheduler runs {int(hv.runs)}, last exit code {hv.lastExit ?? "—"}.</p>}
      <Table cols={["Plugin", "State", "Last run", "Age", { h: "New", num: true }, { h: "Offered", num: true }, { h: "Errors", num: true }]}
        rows={hv.plugins.map((p) => [p.name, p.paused && !p.errors ? <Tag key="s" tone="info">paused (policy): {p.paused}</Tag> : <Tag key="s" tone={p.outcome === "ok" && !p.errors ? "good" : "bad"}>{p.outcome}</Tag>, when(p.finished), <span key="a">{ageLabel(p.ageHours)} {p.stale && stale}</span>, int(p.newRecords), int(p.offered), int(p.errors)])}
        caption="Per-plugin status from the last cycle." />
      <details><summary>Data refresh time per source ({hv.sources.length})</summary><div>
        <Table cols={["Sport", "Source", "Refreshed", "Age"]} rows={hv.sources.map((x) => [x.sport, x.name, when(x.at), <span key="a">{ageLabel(x.ageHours)} {x.stale && stale}</span>])}
          caption="A static archive source can be old without being a fault; stale only means older than 24 hours." />
      </div></details>
    </Section>
  );
}
