import { prospectiveModels, type Problem, nowMs } from "@/lib/data";
import { fx, int, pct, when } from "@/lib/format";
import { ageLabel, prospectiveRows, repeatNote } from "@/lib/compare";
import { ageHours, sampleNote, STALE_HOURS } from "@/lib/upcoming";
import { Calibration } from "@/components/charts";
import { Empty, Facts, Header, Problems, Section, Table, Tag, StatusLegend } from "@/components/ui";

export const metadata = { title: "Prospective Models" };
const ci = (v: [number, number] | null) => (v ? `${fx(v[0], 3)} to ${fx(v[1], 3)}` : "not computable");

export default function Prospective() {
  const problems: Problem[] = [];
  const pm = prospectiveModels(problems);
  const rows = prospectiveRows(pm);
  const age = ageHours(pm?.as_of, nowMs());
  const withBins = rows.filter((r) => r.bins?.length);
  return (
    <>
      <Header title="Prospective model reports" note={<><Tag tone="info">prospective</Tag> Scores of ledger forecasts made before each event, per model version, target and horizon. Records are not independent events: a game forecast several times counts several records but is one game, and games on one date share conditions. Intervals are therefore clustered by game and by date. Research output, not betting advice.</>} />
      <Problems items={problems} />
      <StatusLegend />
      {!pm ? <Empty expects="artifacts/export/prospective_models.json">Run python -m apex.prospective_models to write it. Nothing is shown until it exists.</Empty> : (
        <>
          {(age === null || age > STALE_HOURS) && <div className="notice bad" role="alert"><b>Stale data.</b> This report was written {age === null ? "at an unreadable time" : ageLabel(age)}; anything older than {STALE_HOURS} hours is treated as stale.</div>}
          <Facts items={[["report written", when(pm.as_of)], ["model versions", int(Object.keys(pm.models ?? {}).length)], ["rows (version, target, horizon)", int(rows.length)]]} />
          <Section title="Independent events versus records" aside="the number to trust is games, and for date clustering, dates">
            {rows.length ? (
              <Table cols={["Model version", "Sport", "Target", "Horizon", { h: "Records", num: true }, { h: "Games", num: true }, { h: "Dates", num: true }, "Metric", { h: "Value", num: true }, "95% CI by game", "95% CI by date", { h: "Sample", wrap: true }]}
                rows={rows.map((r) => [r.version, r.sport, r.target, r.horizon, int(r.nRecords), int(r.nGames), int(r.nDates), r.metricName, fx(r.metric, 3), ci(r.ciGame),
                  r.ciDate ? ci(r.ciDate) : <span key="d" className="muted">not computable{r.nDates < 2 ? " (one date)" : ""}</span>,
                  <span key="s" className="muted">{[sampleNote(r.nGames), repeatNote(r)].filter(Boolean).join("; ")}</span>])}
                caption="Records > games means repeated forecasts of the same game; games > dates means games sharing a date. Lower is better for log loss and CRPS." />
            ) : <p className="muted">The report lists no scored model yet. Models appear after outcomes are recorded for their forecasts.</p>}
          </Section>
          <Section title="Calibration" aside="coverage of the central intervals, probability-integral transform, reliability">
            {rows.length ? (
              <Table cols={["Model version", "Target", "Horizon", { h: "Games", num: true }, { h: "50% interval covered", num: true }, { h: "80%", num: true }, { h: "90%", num: true }, { h: "z mean", num: true }, { h: "z sd", num: true }, { h: "ECE", num: true }, "PIT histogram (10 bins)"]}
                rows={rows.map((r) => [r.version, r.target, r.horizon, int(r.nGames), pct(r.coverage50, 0), pct(r.coverage80, 0), pct(r.coverage90, 0), fx(r.zMean, 2), fx(r.zSd, 2), fx(r.ece, 3),
                  r.pit ? <span key="p" className="mono">{r.pit.join(" ")}</span> : <span key="p" className="muted">n/a</span>])}
                caption="Nominal coverage is 50, 80 and 90 percent; a z sd near 1 and a flat PIT histogram indicate a well-calibrated spread. With few games none of this is interpretable." />
            ) : null}
            {withBins.map((r) => (
              <div key={`${r.version}|${r.target}|${r.horizon}`}>
                <h3>Reliability: {r.version}, {r.target}, horizon {r.horizon} ({r.nGames} games)</h3>
                <Calibration series={[{ name: r.version, bins: r.bins as any }]} />
              </div>
            ))}
          </Section>
        </>
      )}
    </>
  );
}
