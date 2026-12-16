/** Pure shaping for the Model Comparison, Prospective Models and Scheduler Health views. No file access here. */
import { disagreement, isPlayer, ageHours, STALE_HOURS, type Disagreement } from "./upcoming.ts";
import { experimentIds } from "./status.ts";

type Rec = Record<string, any>;
const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const obj = (v: unknown): v is Rec => !!v && typeof v === "object" && !Array.isArray(v);
const newest = (a: Rec, b: Rec) => Date.parse(b.generated_at) - Date.parse(a.generated_at) || b.seq - a.seq;

export interface ModelView {
  version: string; rec: Rec; p: number | null; marginMean: number | null; marginQ05: number | null; marginQ95: number | null;
  totalMean: number | null; experimentIds: string[]; alternatives: [string, number][]; nVintages: number;
}
export interface CompareEvent {
  eventId: string; sport: string; start: string; description: string; scored: boolean;
  models: ModelView[]; pSpread: number | null; marginSpread: number | null; disagreement: Disagreement | null;
}
export type EventKind = "scored" | "pending" | "started";
/** Whether a ledger event is prospective-and-scored, awaiting a result, or already started with no result recorded. */
export const eventState = (e: { scored: boolean; start: string }, now: number): EventKind => e.scored ? "scored" : Date.parse(e.start) > now ? "pending" : "started";

/** Events carrying at least two model versions, or one version that records alternative_p_home, grouped by event id. */
export function compareEvents(forecasts: Rec[], outcomes: Rec[], opts: { sport?: string; multiOnly?: boolean } = {}): CompareEvent[] {
  const done = new Set(outcomes.map((o) => o.event_id));
  const by = new Map<string, Rec[]>();
  for (const f of forecasts) {
    if (isPlayer(f)) continue;
    if (opts.sport && String(f.sport).toLowerCase() !== opts.sport) continue;
    by.set(f.event_id, [...(by.get(f.event_id) ?? []), f]);
  }
  const out: CompareEvent[] = [];
  for (const [eventId, rs] of by) {
    const sorted = [...rs].sort(newest);
    const latest = [...new Map(sorted.map((r) => [r.model_version, r] as const).reverse()).values()].sort(newest);
    const models: ModelView[] = latest.map((r) => {
      const d = obj(r.distribution) ? r.distribution : {};
      const alt = obj(r.factors) && obj(r.factors.alternative_p_home) ? r.factors.alternative_p_home : {};
      return {
        version: String(r.model_version), rec: r, p: num(d.p_home) ? d.p_home : null,
        marginMean: num(d.margin_mean) ? d.margin_mean : null, marginQ05: num(d.margin_q05) ? d.margin_q05 : null, marginQ95: num(d.margin_q95) ? d.margin_q95 : null,
        totalMean: num(d.total_mean) ? d.total_mean : null, experimentIds: experimentIds(r.experiment_id),
        alternatives: Object.entries(alt).filter(([, v]) => num(v)) as [string, number][],
        nVintages: sorted.filter((x) => x.model_version === r.model_version).length,
      };
    });
    const multi = models.length > 1 || models.some((m) => m.alternatives.length);
    if (opts.multiOnly && !multi) continue;
    const dis = disagreement(latest);
    const margins = models.map((m) => m.marginMean).filter(num);
    out.push({
      eventId, sport: String(sorted[0].sport).toLowerCase(), start: sorted[0].event_start, description: String(sorted[0].description ?? eventId),
      scored: done.has(eventId), models, disagreement: dis, pSpread: dis && dis.points.length > 1 ? dis.spread : null,
      marginSpread: margins.length > 1 ? Math.max(...margins) - Math.min(...margins) : null,
    });
  }
  return out.sort((a, b) => (b.pSpread ?? -1) - (a.pSpread ?? -1) || a.eventId.localeCompare(b.eventId));
}

/** Per sport and model version: how many game events and records the ledger holds, and how many events overlap another model. */
export function modelCoverage(forecasts: Rec[]) {
  const m = new Map<string, { sport: string; version: string; events: Set<string>; records: number; experiments: Set<string>; first: string; last: string }>();
  for (const f of forecasts) {
    if (isPlayer(f)) continue;
    const k = `${f.sport}|${f.model_version}`;
    const x = m.get(k) ?? { sport: String(f.sport).toLowerCase(), version: String(f.model_version), events: new Set(), records: 0, experiments: new Set(), first: f.generated_at, last: f.generated_at };
    x.events.add(f.event_id); x.records++; experimentIds(f.experiment_id).forEach((e) => x.experiments.add(e));
    if (f.generated_at < x.first) x.first = f.generated_at;
    if (f.generated_at > x.last) x.last = f.generated_at;
    m.set(k, x);
  }
  return [...m.values()].sort((a, b) => a.sport.localeCompare(b.sport) || a.version.localeCompare(b.version));
}

/** Phase III experiments: BB-E19+, NFL-E22+, MLB-E20+, TEN-E17+, MATH-E25+. */
const PHASE3_FROM: Record<string, number> = { BB: 19, NFL: 22, MLB: 20, TEN: 17, MATH: 25 };
export function isPhase3Id(id: string): boolean {
  const m = /^([A-Z]+)-E(\d+)$/.exec(id);
  return !!m && m[1] in PHASE3_FROM && Number(m[2]) >= PHASE3_FROM[m[1]];
}
const PREV_RE = /previously (examined|seen)|already (seen|examined)|seen (in|by) (phase|earlier|the audit)|no fresh holdout/i;
/** True when the test seasons were examined before: stated in the test period, or in the recorded weaknesses. */
export function previouslyExamined(e: Rec): boolean {
  const txt = [e.dataset?.test_period, e.dataset?.selection_data, ...(Array.isArray(e.weaknesses) ? e.weaknesses : [e.weaknesses])].filter((x) => typeof x === "string").join(" | ");
  return PREV_RE.test(txt);
}
export const variantsTried = (e: Rec): number | null => {
  for (const v of [e.meta?.n_variants_tried, e.n_variants_tried, e.scores?.meta?.n_variants_tried]) if (num(v)) return v;
  return null;
};

export interface BoardRow {
  id: string; sport: string; task: string; agent: string; title: string; phase: number | null; status: string; audited: boolean;
  baseline: string; primary: string; metric: string; delta: number | null; lo: number | null; hi: number | null; n: number | null;
  prev: boolean; variants: number | null; phase3: boolean; author: string;
}
export function boardRows(ex: Rec[], opts: { sport?: string; phase?: string; task?: string } = {}): BoardRow[] {
  return ex.filter((e) => e.baseline && e.primary && e.delta_test)
    .filter((e) => (!opts.sport || String(e.sport).toLowerCase() === opts.sport) && (!opts.phase || String(e.phase) === opts.phase) && (!opts.task || e.task === opts.task))
    .map((e) => {
      const d = e.delta_test ?? {}, ci = Array.isArray(d.ci95) ? d.ci95 : [null, null];
      return {
        id: e.id, sport: String(e.sport).toLowerCase(), task: String(e.task ?? ""), agent: String(e.agent ?? ""), title: String(e.title ?? ""),
        phase: num(e.phase) ? e.phase : null, status: String(e.status ?? ""), audited: !!e.audit, baseline: String(e.baseline), primary: String(e.primary),
        metric: String(e.scores?.test?.loss_metric ?? e.loss_metric ?? "loss"), delta: num(d.mean) ? d.mean : null, lo: num(ci[0]) ? ci[0] : null, hi: num(ci[1]) ? ci[1] : null,
        n: num(d.n) ? d.n : null, prev: previouslyExamined(e), variants: variantsTried(e), phase3: isPhase3Id(e.id) || e.phase === 3,
        author: e.audit ? `${e.agent ?? "lab"}; audited ${e.audit.audited_at ?? ""}`.trim() : `${e.agent ?? "lab"} (unaudited)`,
      };
    })
    .sort((a, b) => (b.phase ?? 0) - (a.phase ?? 0) || a.id.localeCompare(b.id, undefined, { numeric: true }));
}

export interface ProspectiveRow {
  version: string; sport: string; target: string; horizon: string; nRecords: number; nGames: number; nDates: number; design: number | null;
  metricName: string; metric: number | null; ciGame: [number, number] | null; ciDate: [number, number] | null;
  coverage50: number | null; coverage80: number | null; coverage90: number | null; zMean: number | null; zSd: number | null;
  ece: number | null; accuracy: number | null; pit: number[] | null; bins: Rec[] | null;
}
const pair = (v: unknown): [number, number] | null => (Array.isArray(v) && num(v[0]) && num(v[1]) ? [v[0], v[1]] : null);
/** One row per model version, target and horizon from artifacts/export/prospective_models.json. */
export function prospectiveRows(pm: Rec | null | undefined): ProspectiveRow[] {
  const rows: ProspectiveRow[] = [];
  if (!obj(pm?.models)) return rows;
  for (const [version, m] of Object.entries<Rec>(pm.models)) {
    for (const [target, t] of Object.entries<Rec>(obj(m?.targets) ? m.targets : {})) {
      const horizons: [string, Rec][] = obj(t.by_horizon) && Object.keys(t.by_horizon).length ? Object.entries<Rec>(t.by_horizon) : [["all", t]];
      for (const [horizon, h] of horizons) {
        const c = obj(h.calibration) ? h.calibration : {}, me = obj(h.metric) ? h.metric : {};
        rows.push({
          version, sport: String(m.sport ?? ""), target, horizon, nRecords: h.n_records ?? 0, nGames: h.n_games ?? 0, nDates: h.n_dates ?? 0,
          design: num(h.design_effect_records_per_game) ? h.design_effect_records_per_game : null,
          metricName: String(me.name ?? "metric"), metric: num(me.value) ? me.value : null, ciGame: pair(me.ci95_game), ciDate: pair(me.ci95_date),
          coverage50: num(c.coverage50) ? c.coverage50 : null, coverage80: num(c.coverage80) ? c.coverage80 : null, coverage90: num(c.coverage90) ? c.coverage90 : null,
          zMean: num(c.z_mean) ? c.z_mean : null, zSd: num(c.z_sd) ? c.z_sd : null, ece: num(c.ece) ? c.ece : null, accuracy: num(h.accuracy) ? h.accuracy : null,
          pit: Array.isArray(c.pit_hist) ? c.pit_hist : null, bins: Array.isArray(c.bins) ? c.bins : null,
        });
      }
    }
  }
  return rows;
}

/** A record count above the independent-event count means records repeat events (several vintages or horizons). */
export const repeatNote = (r: { nRecords: number; nGames: number; nDates: number }): string =>
  r.nRecords > r.nGames ? `${r.nRecords} records are only ${r.nGames} games` : r.nGames > r.nDates ? `${r.nGames} games on ${r.nDates} date(s); games on one date are not independent` : "";

/** Labs the last cycle reported as paused by policy (a string reason in ops.json labs[lab].paused). Not an error. */
export function pausedLabs(labs: unknown): { lab: string; reason: string }[] {
  if (!labs || typeof labs !== "object") return [];
  return Object.entries(labs as Rec).filter(([, v]) => typeof v?.paused === "string" && v.paused).map(([lab, v]) => ({ lab, reason: String(v.paused) }));
}

export interface HealthView {
  present: boolean; fileAgeHours: number | null; fileStale: boolean;
  lastSuccess: { finished: string | null; ageHours: number | null; stale: boolean; records: number | null };
  lastCycleOk: boolean | null; state: string | null; runs: number | null; lastExit: string | null; slots: string[]; nextSlot: string | null; nextSlotPassed: boolean;
  plugins: { name: string; outcome: string; finished: string | null; ageHours: number | null; stale: boolean; paused: string | null; newRecords: number | null; offered: number | null; errors: number }[];
  sources: { name: string; sport: string; at: string; ageHours: number | null; stale: boolean }[];
  warnings: string[]; mostRecentRefresh: { name: string; at: string } | null;
}
/** Shape health.json for display. Anything older than STALE_HOURS (the exporter's own as_of included) is flagged stale, never hidden. */
export function healthView(h: Rec | null | undefined, now: number): HealthView {
  const age = (iso: unknown) => ageHours(iso, now);
  const stale = (iso: unknown) => { const a = age(iso); return a === null || a > STALE_HOURS; };
  const ok = obj(h);
  const ls = ok && obj(h.last_successful_cycle) ? h.last_successful_cycle : {};
  const refresh = ok && obj(h.last_data_refresh) ? h.last_data_refresh : {};
  const sources = Object.entries(refresh).filter(([, v]) => typeof v === "string").map(([k, v]) => {
    const i = k.indexOf(": ");
    return { name: i > 0 ? k.slice(i + 2) : k, sport: i > 0 ? k.slice(0, i) : "", at: v as string, ageHours: age(v), stale: stale(v) };
  }).sort((a, b) => Date.parse(b.at) - Date.parse(a.at));
  const nextSlot = ok && typeof h.next_expected_slot_local === "string" ? h.next_expected_slot_local : null;
  const sched = ok && obj(h.scheduler) ? h.scheduler : {};
  return {
    present: ok, fileAgeHours: ok ? age(h.as_of) : null, fileStale: !ok || stale(h.as_of),
    lastSuccess: { finished: ls.finished ?? null, ageHours: age(ls.finished), stale: stale(ls.finished), records: num(ls.ledger_records) ? ls.ledger_records : null },
    lastCycleOk: ok && obj(h.last_cycle) && typeof h.last_cycle.ok === "boolean" ? h.last_cycle.ok : null,
    state: sched.state ?? null, runs: num(sched.runs) ? sched.runs : null, lastExit: sched.last_exit_code ?? null,
    slots: Array.isArray(sched.slots_local) ? sched.slots_local : [], nextSlot, nextSlotPassed: nextSlot !== null && Date.parse(nextSlot) < now,
    plugins: Object.entries<Rec>(ok && obj(h.plugins) ? h.plugins : {}).map(([name, p]) => ({
      name, outcome: typeof p?.paused === "string" && p.paused && !(Array.isArray(p?.errors) && p.errors.length) ? "paused" : String(p?.outcome ?? "unknown"), finished: p?.last_run_finished ?? null, ageHours: age(p?.last_run_finished), stale: stale(p?.last_run_finished),
      paused: typeof p?.paused === "string" && p.paused ? p.paused : null, newRecords: num(p?.new_records) ? p.new_records : null, offered: num(p?.offered) ? p.offered : null, errors: Array.isArray(p?.errors) ? p.errors.length : 0,
    })),
    sources, warnings: ok && Array.isArray(h.warnings) ? h.warnings.map(String) : [], mostRecentRefresh: sources[0] ? { name: sources[0].sport ? `${sources[0].sport}: ${sources[0].name}` : sources[0].name, at: sources[0].at } : null,
  };
}
export const ageLabel = (a: number | null) => a === null ? "unknown age" : a < 1 ? `${Math.round(a * 60)} min ago` : a < 48 ? `${a.toFixed(1)} h ago` : `${(a / 24).toFixed(1)} d ago`;
