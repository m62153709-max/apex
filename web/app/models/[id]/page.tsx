import Link from "next/link";
import { notFound } from "next/navigation";
import { experiments, hypotheses, sportKey, type Problem } from "@/lib/data";
import { fx, int, isNum, pct, signed, show, verdict, when } from "@/lib/format";
import { auditBadge } from "@/lib/status";
import { Badge, Bullets, Empty, Facts, Header, JsonView, Problems, Section, Table, Tag } from "@/components/ui";
import { Calibration, Forest, SeasonLines } from "@/components/charts";
import { HypothesisTable, testN } from "@/components/research";

const METRICS = [["brier", "Brier"], ["log_loss", "Log loss"], ["accuracy", "Accuracy"], ["ece", "ECE"], ["mae", "MAE"], ["rmse", "RMSE"],
  ["bias", "Bias"], ["crps", "CRPS"], ["log_score", "Log score"], ["coverage50", "Cov 50"], ["coverage80", "Cov 80"], ["coverage95", "Cov 95"]] as const;

export default async function Experiment({ params, searchParams }: { params: Promise<{ id: string }>; searchParams: Promise<{ split?: string }> }) {
  const id = decodeURIComponent((await params).id);
  const problems: Problem[] = [];
  const e = experiments(problems).find((x) => x.id === id);
  if (!e) notFound();
  const splits = Object.keys(e.scores ?? {}).sort();
  const want = (await searchParams).split;
  const split = want && splits.includes(want) ? want : splits.includes("test") ? "test" : splits[0];
  const s = split ? e.scores![split] : null;
  const metric: string = s?.loss_metric ?? "";
  const names = Object.keys(s?.models ?? {}).sort((a, b) => (a === e.baseline ? -1 : b === e.baseline ? 1 : a === e.primary ? -1 : b === e.primary ? 1 : 0));
  const present = METRICS.filter(([k]) => names.some((n) => isNum(s?.models[n]?.[k])));
  const role = (n: string) => (n === e.primary ? "primary" : n === e.baseline ? "baseline" : /^market/i.test(n) ? "benchmark only" : "");
  const compared = names.filter((n) => isNum(s?.vs_baseline?.[n]?.mean));
  const seasons = Object.keys(s?.by_season ?? {}).sort();
  const pair = [...new Set([e.primary, e.baseline])].filter((n): n is string => !!n && names.includes(n));
  const calib = pair.filter((n) => s?.calibration?.[n]?.length).map((n) => ({ name: `${n} (${role(n)})`, bins: s!.calibration[n] }));
  const v = verdict(e.delta_test);
  const hy = hypotheses(problems).filter((h) => e.hypothesis_ids?.includes(h.id));
  const ds = e.dataset ?? {};

  return (
    <>
      <Header title={`${e.id} · ${e.title}`} note={<><Badge b={auditBadge(e.status, !!e.audit)} /> &nbsp; phase {e.phase ?? 1} &nbsp; <Tag tone={v.tone}>{v.text}</Tag> &nbsp; <Link href={`/sports/${sportKey(e.sport)}`}>{e.sport}</Link>{e.agent ? ` · ${e.agent}` : ""}</>} />
      <Problems items={problems} />
      {!e.audit && <div className="notice warn"><b>Not independently audited.</b> Treat as the authoring lab&rsquo;s own result.</div>}
      <Facts items={[
        ["task", e.task], ["phase", String(e.phase ?? 1)], ["n train", int(ds.n_train)], ["n validation", int(ds.n_val)], ["n test", int(testN(e))],
        ["baseline", e.baseline], ["primary", e.primary], ["Δ test", signed(e.delta_test?.mean)],
        ["95% CI by date", e.delta_test?.ci95 ? `${signed(e.delta_test.ci95[0])} … ${signed(e.delta_test.ci95[1])}` : null],
        ["95% CI by week", e.delta_test?.ci95_week ? `${signed(e.delta_test.ci95_week[0])} … ${signed(e.delta_test.ci95_week[1])}` : "not computed"],
      ]} />

      <div className="split">
        <Section title="Interpretation (author)"><Bullets value={e.interpretation} /></Section>
        <Section title="Weaknesses"><Bullets value={e.weaknesses} /></Section>
      </div>

      {!s ? (
        <Section title="Scores"><Empty expects="artifacts/export/leaderboard.json">Saved but not yet scored. Run <code>uv run python -m apex.scoring</code>.</Empty></Section>
      ) : (
        <>
          <Section title="Model comparison" aside={
            <ul className="tabs">{splits.map((x) => <li key={x}><Link href={`?split=${x}`} scroll={false} aria-current={x === split ? "true" : undefined}>{x === "val" ? "validation" : x}</Link></li>)}</ul>
          }>
            <Table
              cols={["Model", "Role", { h: "n", num: true }, ...present.map(([, h]) => ({ h, num: true })), { h: `Δ ${metric}`, num: true }, { h: "95% CI (date)", num: true }, { h: "95% CI (week)", num: true }, { h: "p", num: true }]}
              rows={names.map((n) => {
                const m = s.models[n], d = s.vs_baseline?.[n];
                return [n, role(n), int(m.n),
                  ...present.map(([k]) => (k === "accuracy" || k.startsWith("coverage") ? pct(m[k]) : fx(m[k]))),
                  signed(d?.mean), d?.ci95 ? `[${signed(d.ci95[0])}, ${signed(d.ci95[1])}]` : null,
                  d?.ci95_week ? `[${signed(d.ci95_week[0])}, ${signed(d.ci95_week[1])}]` : null, fx(d?.p, 4)];
              })}
              caption={`${split === "val" ? "Validation split: used for tuning and selection, so optimistic." : "Test split."} Δ is against the baseline, negative is better. Loss: ${metric}.`}
            />
            {compared.length > 0 && (
              <Forest unit={metric.replace("_", " ")} rows={compared.map((n) => ({ label: n + (n === e.primary ? " (primary)" : ""), mean: s.vs_baseline[n].mean, lo: s.vs_baseline[n].ci95[0], hi: s.vs_baseline[n].ci95[1] }))} />
            )}
          </Section>

          <div className="split">
            <Section title={e.task === "binary" ? "Calibration" : "Interval coverage"}>
              {e.task === "binary" ? (
                calib.length ? (
                  <>
                    <Calibration series={calib} />
                    <details><summary>Bin table</summary><div>
                      <Table cols={["Model", "Bin", { h: "n", num: true }, { h: "Predicted", num: true }, { h: "Observed", num: true }, { h: "95% interval", num: true }]}
                        rows={calib.flatMap((c) => c.bins.map((b: any) => [c.name, `${b.lo.toFixed(1)}–${b.hi.toFixed(1)}`, int(b.n), fx(b.mean_p, 3), fx(b.freq, 3), `${fx(b.freq_lo, 3)}–${fx(b.freq_hi, 3)}`]))} />
                    </div></details>
                  </>
                ) : <p className="muted">No calibration bins for this split.</p>
              ) : pair.some((n) => isNum(s.models[n]?.coverage80)) ? (
                <Table cols={["Model", "Nominal", { h: "Observed", num: true }, { h: "Gap (pts)", num: true }]}
                  rows={pair.flatMap((n) => [50, 80, 95].filter((l) => isNum(s.models[n][`coverage${l}`])).map((l) =>
                    [n, `${l}%`, pct(s.models[n][`coverage${l}`]), signed(s.models[n][`coverage${l}`] * 100 - l, 1)]))}
                  caption={`Share of outcomes inside the ${e.task === "count" ? "predictive-distribution (pmf)" : e.task === "quantile" ? "predictive-quantile" : "Gaussian predictive"} interval.`} />
              ) : <p className="muted">These models give point predictions only, so coverage is undefined.</p>}
            </Section>

            <Section title="Stability by season">
              {seasons.length ? (
                <>
                  <SeasonLines unit={metric} seasons={seasons} series={pair.map((n) => ({ name: `${n} (${role(n)})`, values: seasons.map((y) => s.by_season[y]?.[n]?.[metric] ?? null) }))} />
                  <Table cols={["Season", { h: "n", num: true }, ...pair.map((n) => ({ h: n, num: true })), { h: "Δ", num: true }]}
                    rows={seasons.map((y) => {
                      const a = s.by_season[y]?.[e.primary!]?.[metric], b = s.by_season[y]?.[e.baseline!]?.[metric];
                      return [y, int(s.by_season[y]?.[pair[0]]?.n), ...pair.map((n) => fx(s.by_season[y]?.[n]?.[metric])), isNum(a) && isNum(b) ? signed(a - b) : null];
                    })} />
                </>
              ) : <p className="muted">No per-season breakdown.</p>}
            </Section>
          </div>

          <Section title="Ablations">
            {e.ablations?.length ? (
              <Table cols={["Change", "Variable group", "Model", { h: metric, num: true }, { h: "vs primary", num: true }, { h: "Note", wrap: true }]}
                rows={e.ablations.map((a: any) => {
                  const val = s.models[a.model]?.[metric], p = s.models[e.primary!]?.[metric];
                  return ["removed" in a ? "removed" : "added", show(a.removed ?? a.added), a.model, fx(val), isNum(val) && isNum(p) ? signed(val - p) : null, a.note];
                })}
                caption={`${split} split. "vs primary" is the ablated model's loss minus the primary's (positive: ablated model is worse). Point difference only; no interval.`} />
            ) : <Empty expects={`research/experiments/${e.id}.json (ablations)`}>No ablations reported for this experiment.</Empty>}
          </Section>
        </>
      )}

      <Section title="Configurations">
        {Object.keys(e.models ?? {}).length ? (
          <Table cols={["Model", { h: "Description", wrap: true }, { h: "Parameters", wrap: true }, { h: "Complexity", wrap: true }]}
            rows={Object.entries(e.models!).map(([n, m]: [string, any]) => [n, m?.description, show(m?.params), show(m?.complexity)])} />
        ) : <p className="muted">No configuration recorded.</p>}
      </Section>

      <div className="split">
        <Section title="Dataset and splits"><JsonView value={ds} /></Section>
        <Section title="Independent audit">
          {e.audit ? <JsonView value={e.audit} /> : <Empty expects={`research/audits/${e.id}.json`}>No audit record.</Empty>}
        </Section>
      </div>

      <Section title="Next action and reproduction" aside={e.saved_at ? `saved ${when(e.saved_at)}` : undefined}>
        <Bullets value={e.next_action} />
        {e.run_command && <p>Re-run: <code>{e.run_command}</code></p>}
      </Section>
      {hy.length > 0 && <Section title="Hypotheses tested"><HypothesisTable rows={hy} /></Section>}
    </>
  );
}
