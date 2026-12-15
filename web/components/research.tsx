/** Server components shared across sections. */
import Link from "next/link";
import { nowMs, sportKey, type Experiment, type Hypothesis } from "@/lib/data";
import { fx, int, signed, verdict, isNum, when, pct, DASH } from "@/lib/format";
import { scoreForecast, type LedgerRecord } from "@/lib/ledger";
import { Badge, Empty, Table, Tag } from "./ui";
import { auditBadge } from "@/lib/status";
import { isPlayer } from "@/lib/upcoming";
import { Forest } from "./charts";

const ci = (c?: number[]) => (c ? `[${signed(c[0])}, ${signed(c[1])}]` : DASH);

export const testN = (e: Experiment) => e.primary_test?.n ?? e.dataset?.n_test;

export function ExperimentTable({ rows, empty = "No experiment has been saved yet." }: { rows: Experiment[]; empty?: string }) {
  if (!rows.length) return <Empty expects="artifacts/export/leaderboard.json, research/experiments/*.json">{empty}</Empty>;
  return (
    <Table
      cols={["ID", "Sport", { h: "Experiment", wrap: true }, "Status", "Ph", { h: "n test", num: true }, "Loss",
        { h: "Baseline", num: true }, { h: "Primary", num: true }, { h: "Δ", num: true }, { h: "95% CI by date", num: true }, { h: "95% CI by week", num: true }, "Test verdict"]}
      rows={rows.map((e) => {
        const m = e.scores?.test?.loss_metric as string | undefined;
        const d = e.delta_test, v = verdict(d);
        return [
          <Link key="i" className="mono" href={`/models/${encodeURIComponent(e.id)}`}>{e.id}</Link>,
          e.sport, e.title, <Badge key="s" b={auditBadge(e.status, !!e.audit)} />, e.phase ?? 1, int(testN(e)), m ?? "unscored",
          fx(m && e.baseline_test?.[m]), fx(m && e.primary_test?.[m]), signed(d?.mean),
          ci(d?.ci95), ci(d?.ci95_week),
          <Tag key="v" tone={v.tone}>{v.text}</Tag>,
        ];
      })}
      caption="Δ = primary − baseline loss on the chronological test split (negative is better); bootstrap CIs clustered by date and by week, computed by apex.scoring. Losses on different tasks or datasets are not comparable."
    />
  );
}

/** One forest plot per loss metric: deltas in different units never share an axis. */
export function DeltaForests({ rows }: { rows: Experiment[] }) {
  const groups = new Map<string, Experiment[]>();
  for (const e of rows) {
    if (!e.delta_test?.ci95 || !isNum(e.delta_test.mean)) continue;
    const m = e.scores?.test?.loss_metric ?? "loss";
    groups.set(m, [...(groups.get(m) ?? []), e]);
  }
  if (!groups.size) return <Empty expects="artifacts/export/leaderboard.json">No scored test comparisons yet.</Empty>;
  return (
    <div className="split">
      {[...groups].map(([m, es]) => (
        <div key={m}>
          <h3>{m.replace("_", " ")}{m !== "log_loss" ? " (units depend on the sport)" : ""}</h3>
          <Forest width={560} labelWidth={130} unit={m.replace("_", " ")} rows={es.map((e) => ({
            label: `${e.id} · ${e.sport}`, mean: e.delta_test.mean, lo: e.delta_test.ci95[0], hi: e.delta_test.ci95[1],
            note: e.status, href: `/models/${encodeURIComponent(e.id)}`,
          }))} />
        </div>
      ))}
    </div>
  );
}

export function HypothesisTable({ rows }: { rows: Hypothesis[] }) {
  if (!rows.length) return <Empty expects="research/hypotheses/*.json">No hypotheses registered yet.</Empty>;
  return (
    <Table
      cols={["ID", "Sport", { h: "Hypothesis", wrap: true }, "Status", { h: "Finding", wrap: true }, "Experiments"]}
      rows={rows.map((h) => [
        <span key="i" className="mono">{h.id}</span>, h.sport, h.title, <Tag key="s">{h.status}</Tag>,
        h.finding ? String(h.finding) : <span className="muted">no finding yet</span>,
        (Array.isArray(h.experiments) ? h.experiments : []).map((x: string) => (
          <Link key={x} className="mono" href={`/models/${encodeURIComponent(x)}`}>{x} </Link>
        )),
      ])}
    />
  );
}

export function forecastRows(forecasts: LedgerRecord[], outcomes: LedgerRecord[], now = nowMs()) {
  const byEvent = new Map(outcomes.map((o) => [o.event_id, o]));
  return forecasts.map((f) => {
    const o = byEvent.get(f.event_id);
    const s = scoreForecast(f.distribution, o?.outcome);
    const scored = s.brier !== null || s.marginError !== null;
    const state: "pending" | "awaiting" | "scored" | "unrecognised" =
      !o ? (Date.parse(f.event_start) > now ? "pending" : "awaiting") : scored || isPlayer(f) ? "scored" : "unrecognised";
    return { f, o, s, state };
  });
}
export type ForecastRow = ReturnType<typeof forecastRows>[number];

export const STATE_TAG = {
  pending: <Tag tone="info">Pending — unscored</Tag>,
  awaiting: <Tag tone="warn">Started, no outcome — unscored</Tag>,
  scored: <Tag tone="good">Scored</Tag>,
  unrecognised: <Tag tone="warn">Outcome recorded, not auto-scorable</Tag>,
};

export function ForecastTable({ rows }: { rows: ForecastRow[] }) {
  return (
    <Table
      cols={[{ h: "#", num: true }, "Event start", "Sport", { h: "Event", wrap: true }, "Model", "Generated",
        { h: "P", num: true }, { h: "Margin mean", num: true }, { h: "Result", num: true }, { h: "Margin err.", num: true },
        { h: "Log loss", num: true }, "State"]}
      rows={rows.map(({ f, s, state }) => [
        <Link key="l" href={`/forecasts/${f.seq}`}>{f.seq}</Link>,
        when(f.event_start), sportKey(f.sport), <Link key="d" href={`/forecasts/${f.seq}`}>{f.description}</Link>,
        <span key="m" className="mono">{f.model_version}</span>, when(f.generated_at),
        s.p === null ? DASH : `${s.pKey!.replace("p_", "")} ${pct(s.p)}`, fx(s.marginPred, 1),
        s.margin !== null ? signed(s.margin, 0) : s.y === null ? DASH : s.y ? "yes" : "no",
        signed(s.marginError, 1), fx(s.logLoss, 3), STATE_TAG[state],
      ])}
      caption="Forecasts are append-only and shown as recorded. P is the probability of the named side; margin is home minus away."
    />
  );
}
