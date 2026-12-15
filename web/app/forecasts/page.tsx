import Link from "next/link";
import { badgeLookup, experiments, ledger, prospective, sportKey, type Problem } from "@/lib/data";
import { type ChainStatus } from "@/lib/ledger";
import { fx, int, isNum, pct, signed, when } from "@/lib/format";
import { isPlayer, sampleNote } from "@/lib/upcoming";
import { Badge, Empty, Facts, Header, Problems, Section, Table, Tag, StatusLegend } from "@/components/ui";
import { Calibration } from "@/components/charts";
import { ForecastTable, forecastRows } from "@/components/research";

export const metadata = { title: "Forecast Performance" };

function Chain({ name, c }: { name: string; c: ChainStatus | null }) {
  if (!c) return <p><Tag tone="none">{name}: file not yet created</Tag></p>;
  return c.ok
    ? <p><Tag tone="good">{name}: chain verified, {c.count} records</Tag></p>
    : <div className="notice bad" role="alert"><b>{name}: CHAIN BROKEN at record {c.brokenAt}</b> — {c.reason}. Records from that point cannot be trusted as original.</div>;
}

export default function Forecasts() {
  const problems: Problem[] = [];
  const l = ledger();
  const pr = prospective(problems);
  const badges = badgeLookup(experiments(problems));
  const rows = forecastRows(l.forecasts, l.outcomes).filter((r) => !isPlayer(r.f));
  const summary = pr?.summary ?? [];
  const smallest = summary.filter((s) => sampleNote(s.n)).length;
  const calib = summary.filter((s) => s.target === "win" && s.calibration?.length && s.n >= 30);
  const waiting = rows.filter((r) => r.state !== "scored").sort((a, b) => Date.parse(a.f.event_start) - Date.parse(b.f.event_start));
  const done = rows.filter((r) => r.state === "scored").sort((a, b) => Date.parse(b.f.event_start) - Date.parse(a.f.event_start));
  const exOf = (mv: string) => [...new Set(l.forecasts.filter((f) => f.model_version === mv).map((f) => String(f.experiment_id)))].flatMap(badges);

  return (
    <>
      <Header title="Forecast Performance" note="Prospective only: forecasts recorded before events started, scored after an outcome is recorded." />
      <div className="notice">
        <b>Not backtests.</b> Retrospective results on past seasons are in the <Link href="/models">Model Laboratory</Link> and are never pooled with the numbers on this page.
      </div>
      <Problems items={problems} />
      <StatusLegend />

      {!pr ? (
        <Section title="Prospective scores"><Empty expects="artifacts/export/prospective.json">No prospective scoring has been exported. Run <code>uv run python -m apex.prospective</code>.</Empty></Section>
      ) : (
        <>
          <Facts items={[
            ["forecasts", int(pr.n_forecasts)], ["outcomes recorded", int(pr.n_outcomes)], ["pending", int(pr.n_pending)], ["scored as of", when(pr.as_of)],
          ]} />
          {l.forecasts.length !== pr.n_forecasts && <div className="notice warn">The ledger now holds {l.forecasts.length} forecasts but these scores cover {pr.n_forecasts}. Re-run scoring.</div>}
          {smallest > 0 && <div className="notice warn" role="status"><b>Small samples.</b> {smallest} of {summary.length} rows below rest on fewer than 100 scored forecasts. Do not rank models on them.</div>}
          <Section title="Prospective scores by sport, model and horizon">
            {summary.length ? (
              <Table
                cols={["Sport", "Model", "Named backtest", "Horizon", "Kind", "Target", { h: "n", num: true }, "Sample",
                  { h: "Log loss / CRPS", num: true }, { h: "Accuracy", num: true }, { h: "MAE", num: true }, { h: "50% hit", num: true }, { h: "80% hit", num: true }, { h: "90% hit", num: true }]}
                rows={summary.map((s) => [
                  s.sport, <span key="m" className="mono">{s.model_version}</span>,
                  <span key="b">{exOf(s.model_version).map((b) => <Badge key={b.id} b={b.badge} />)}</span>,
                  s.horizon, s.kind, String(s.target).replace("stat:", ""), int(s.n),
                  sampleNote(s.n) ? <Tag key="n" tone="warn">{sampleNote(s.n)}</Tag> : "n ≥ 100",
                  fx(s.log_loss ?? s.crps, 3), isNum(s.accuracy) ? pct(s.accuracy) : null, fx(s.mae, 2),
                  isNum(s.coverage50) ? pct(s.coverage50) : null, isNum(s.coverage80) ? pct(s.coverage80) : null, isNum(s.coverage90) ? pct(s.coverage90) : null,
                ])}
                caption="Computed by apex.prospective. Win targets report log loss; margin, total and player statistics report CRPS. Player statistics are scored only for players who played."
              />
            ) : <Empty expects="artifacts/export/prospective.json">No forecast has an outcome yet, so there is nothing to score.</Empty>}
          </Section>
          <Section title="Prospective calibration">
            {calib.length ? (
              <div className="split">
                {calib.map((s) => (
                  <div key={`${s.model_version}${s.horizon}${s.kind}`}>
                    <h3>{s.sport} · {s.model_version} · {s.horizon} · n={s.n}{sampleNote(s.n) ? ` · ${sampleNote(s.n)}` : ""}</h3>
                    <Calibration series={[{ name: s.model_version, bins: s.calibration }]} />
                  </div>
                ))}
              </div>
            ) : <Empty>No model, horizon and sport group has 30 scored probabilities yet, so no reliability diagram is drawn.</Empty>}
          </Section>
          <Section title="Scored games" aside={`${pr.scored_games?.length ?? 0}`}>
            {pr.scored_games?.length ? (
              <Table cols={["Sport", { h: "Event", wrap: true }, "Start", "Generated", "Horizon", "Model", { h: "P(home)", num: true }, { h: "Margin mean", num: true }, { h: "Actual", num: true }]}
                rows={pr.scored_games.map((g) => [g.sport, <Link key="l" href={`/forecasts/${g.seq}`}>{g.description}</Link>, when(g.event_start), when(g.generated_at),
                  g.horizon ?? "unspecified", <span key="m" className="mono">{g.model_version}</span>, pct(g.p_home), fx(g.margin_mean, 1), signed(g.margin, 0)])} />
            ) : <p className="muted">None yet.</p>}
          </Section>
        </>
      )}

      <Section title="Ledger integrity">
        <Chain name="forecasts.jsonl" c={l.forecastChain} />
        <Chain name="outcomes.jsonl" c={l.outcomeChain} />
        <p className="muted">SHA-256 chain recomputed on each load. It detects edited, removed or reordered records, but not removal of records from the end of the file.</p>
      </Section>
      <Section title="Unscored game forecasts" aside={`${waiting.length}`}>
        {waiting.length ? <details><summary>Show {waiting.length} ledger records</summary><div><ForecastTable rows={waiting} /></div></details> : <p className="muted">None.</p>}
      </Section>
      <Section title="Game forecasts with an outcome" aside={`${done.length}`}>
        {done.length ? <ForecastTable rows={done} /> : <Empty expects="artifacts/ledger/outcomes.jsonl">No outcomes recorded yet.</Empty>}
      </Section>
      <p className="muted">Player forecasts ({l.forecasts.filter((f) => isPlayer(f)).length}) are listed under <Link href="/players?past=1">Player Distributions</Link>. Sports: {[...new Set(rows.map((r) => sportKey(r.f.sport)))].join(", ") || "none"}.</p>
    </>
  );
}
