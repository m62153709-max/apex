/** Server-only readers over the research repository. Every reader tolerates missing or half-written files. */
import fs from "node:fs";
import path from "node:path";
import { parseJson } from "./json";
import { pausedLabs } from "./compare";
import { auditBadge, experimentIds, type Badge } from "./status";
import { readLedger, type ChainStatus, type LedgerRecord } from "./ledger";

import { clockFor, readDemoManifest, resolveRoot } from "./root";

const INFO = resolveRoot(process.env, /*turbopackIgnore: true*/ process.cwd());
export const ROOT = INFO.root;
export const IS_DEMO = INFO.demo;
/** "Now" for every page. Real wall-clock time, except in demo mode where it is frozen at the synthetic data's reference time. */
export const nowMs = () => clockFor(INFO);
export const demoManifest = () => (IS_DEMO ? readDemoManifest(ROOT) : null);

export type Problem = { file: string; error: string };
const at = (rel: string) => path.join(/*turbopackIgnore: true*/ ROOT, rel);

export function list(rel: string, ext: string[] = []): string[] {
  try {
    return fs.readdirSync(at(rel), { withFileTypes: true, recursive: true })
      .filter((d) => d.isFile() && !d.name.startsWith(".") && (!ext.length || ext.some((e) => d.name.endsWith(e))))
      .map((d) => path.relative(at(rel), path.join(d.parentPath, d.name)))
      .sort();
  } catch { return []; }
}
export function text(rel: string): string | null {
  try { return fs.readFileSync(at(rel), "utf8"); } catch { return null; }
}
export function mtime(rel: string): Date | null {
  try { return fs.statSync(at(rel)).mtime; } catch { return null; }
}
export function json<T = any>(rel: string, problems?: Problem[]): T | null {
  const t = text(rel);
  if (t === null) return null;
  try { return parseJson(t) as T; }
  catch (e) {
    problems?.push({ file: rel, error: (e as Error).message });
    return null;
  }
}
export function jsonl<T = any>(rel: string, problems?: Problem[]): T[] {
  const out: T[] = [];
  let bad = 0;
  for (const l of (text(rel) ?? "").split("\n")) {
    if (!l.trim()) continue;
    try { out.push(parseJson(l) as T); } catch { bad++; }
  }
  if (bad) problems?.push({ file: rel, error: `${bad} unreadable line(s)` });
  return out;
}

export const sportKey = (s: unknown) => String(s ?? "unknown").trim().toLowerCase().replace(/[^a-z0-9]+/g, "-");
const ALIAS: Record<string, string> = { ncaab: "ncaam" };
/** Sports named by a free-text field such as "NBA, NFL, tennis excluded"; "all" and exclusions name none. */
export const sportsNamed = (s: unknown) =>
  String(s ?? "").split(/[,;/+]/).filter((t) => t.trim() && !/excluded|^\s*all\s*$/i.test(t)).map((t) => ALIAS[sportKey(t)] ?? sportKey(t));
export const asList = (v: unknown): any[] => (Array.isArray(v) ? v : v === undefined || v === null || v === "" ? [] : [v]);

export interface Experiment {
  id: string; agent?: string; sport: string; title: string; task?: string; status: string;
  baseline?: string; primary?: string; hypothesis_ids?: string[]; interpretation?: unknown; weaknesses?: unknown;
  next_action?: unknown; run_command?: string; saved_at?: string; audit?: any; phase?: number; dataset?: Record<string, any>;
  models?: Record<string, any>; ablations?: any[] | null; scores?: Record<string, any>;
  baseline_test?: any; primary_test?: any; delta_test?: any;
}

/** Scored rows from the leaderboard export, plus saved-but-unscored experiment records. Current audits win. */
export function experiments(problems: Problem[] = []): Experiment[] {
  const byId = new Map<string, Experiment>();
  for (const f of list("research/experiments", [".json"])) {
    const m = json<Experiment>(`research/experiments/${f}`, problems);
    if (m?.id) byId.set(m.id, m);
  }
  const board = json<Experiment[]>("artifacts/export/leaderboard.json", problems);
  for (const r of Array.isArray(board) ? board : []) if (r?.id) byId.set(r.id, { ...byId.get(r.id), ...r });
  return [...byId.values()]
    .map((e) => {
      const audit = /^[\w.-]+$/.test(e.id) ? json(`research/audits/${e.id}.json`, problems) : null;
      return audit ? { ...e, audit, status: audit.status ?? e.status } : e;
    })
    .sort((a, b) => a.id.localeCompare(b.id));
}

/** Badge per experiment named in a ledger record's experiment_id. */
export function badgeLookup(ex: Experiment[] = experiments()) {
  const byId = new Map(ex.map((e) => [e.id, e]));
  return (experimentId: unknown): { id: string; known: boolean; badge: Badge }[] => {
    const ids = experimentIds(experimentId);
    return (ids.length ? ids : [String(experimentId ?? "none named")]).map((id) => {
      const e = byId.get(id);
      return { id, known: !!e, badge: auditBadge(e?.status, !!e?.audit) };
    });
  };
}

export interface IntelItem { id?: string; sport: string; headline: string; event_time: string; published_at: string; [k: string]: any }
export const intelItems = (problems: Problem[] = []): IntelItem[] => {
  const v = json<any>("artifacts/export/intelligence.json", problems);
  return Array.isArray(v?.items) ? v.items : [];
};

export interface Ops { started?: string; finished?: string; ledger_records?: number; labs?: Record<string, any> }
export const ops = (problems: Problem[] = []) => json<Ops>("artifacts/export/ops.json", problems);

export interface Prospective {
  as_of: string; n_forecasts: number; n_outcomes: number; n_pending: number;
  summary: Record<string, any>[]; scored_games: Record<string, any>[];
}
export const prospective = (problems: Problem[] = []) => json<Prospective>("artifacts/export/prospective.json", problems);

export interface Hypothesis { id: string; title: string; sport?: string; status: string; [k: string]: any }
export function hypotheses(problems: Problem[] = []): Hypothesis[] {
  return list("research/hypotheses", [".json"]).flatMap((f) => {
    const v = json(`research/hypotheses/${f}`, problems);
    return (Array.isArray(v) ? v : []).filter((h) => h?.id).map((h) => ({ ...h, file: f }));
  });
}

export interface SportExport {
  key: string; sport?: string; title?: string; as_of?: string; datasets?: any[]; tables?: any[];
  assumptions?: string[]; limitations?: string[]; simulator?: any;
}
export function sportExports(problems: Problem[] = []): SportExport[] {
  return list("artifacts/export/sports", [".json"]).flatMap((f) => {
    const v = json(`artifacts/export/sports/${f}`, problems);
    return v && typeof v === "object" && !Array.isArray(v) ? [{ ...v, key: sportKey(f.replace(/\.json$/, "")) }] : [];
  });
}

export function manifests(problems: Problem[] = []) {
  return list("data/manifests", [".jsonl"]).map((f) => {
    const rows = jsonl(`data/manifests/${f}`, problems);
    return {
      sport: sportKey(f.replace(/\.jsonl$/, "")), files: rows.length,
      bytes: rows.reduce((s, r) => s + (Number(r.bytes) || 0), 0),
      sources: [...new Set(rows.map((r) => String(r.source ?? "unrecorded")))],
      licenses: [...new Set(rows.map((r) => String(r.license ?? "unrecorded")))],
      latest: rows.map((r) => String(r.fetched_at ?? "")).sort().at(-1) || null,
      rows,
    };
  });
}

export interface Ledger {
  forecasts: LedgerRecord[]; outcomes: LedgerRecord[];
  forecastChain: ChainStatus | null; outcomeChain: ChainStatus | null;
}
let ledgerMemo: { key: string; value: Ledger } | null = null;
/** Verified ledger. Memoised on file mtime and size so one request (layout plus page) verifies the hash chain once. */
export function ledger(): Ledger {
  const stamp = (rel: string) => { try { const s = fs.statSync(at(rel)); return `${s.mtimeMs}:${s.size}`; } catch { return "absent"; } };
  const key = `${stamp("artifacts/ledger/forecasts.jsonl")}|${stamp("artifacts/ledger/outcomes.jsonl")}`;
  if (ledgerMemo?.key === key) return ledgerMemo.value;
  const f = text("artifacts/ledger/forecasts.jsonl"), o = text("artifacts/ledger/outcomes.jsonl");
  const fr = f === null ? null : readLedger(f), or = o === null ? null : readLedger(o);
  const value = { forecasts: fr?.records ?? [], outcomes: or?.records ?? [], forecastChain: fr?.chain ?? null, outcomeChain: or?.chain ?? null };
  ledgerMemo = { key, value };
  return value;
}

/** Markdown and structured documents shown by the Research Archive. */
export const ARCHIVE = [
  { key: "reports", title: "Reports", dir: "research/reports" },
  { key: "replications", title: "Replications", dir: "research/replications" },
  { key: "audits", title: "Audits", dir: "research/audits" },
  { key: "literature", title: "Literature", dir: "research/literature" },
  { key: "hypotheses", title: "Hypothesis files", dir: "research/hypotheses" },
] as const;
export const documents = (dir: string) => list(dir, [".md", ".json", ".jsonl", ".bib", ".txt"]);

export function sportsIndex(): string[] {
  const keys = new Set<string>();
  sportExports().forEach((s) => keys.add(s.key));
  experiments().forEach((e) => keys.add(sportKey(e.sport)));
  manifests().forEach((m) => keys.add(m.sport));
  ledger().forecasts.forEach((f) => keys.add(sportKey(f.sport)));
  hypotheses().map((h) => sportsNamed(h.sport)).filter((s) => s.length === 1).forEach((s) => keys.add(s[0]));
  return [...keys].sort();
}

export const dailyReport = (problems: Problem[] = []) => json<Record<string, any>>("artifacts/export/daily_report.json", problems);
export const prospectiveModels = (problems: Problem[] = []) => json<Record<string, any>>("artifacts/export/prospective_models.json", problems);
export const health = (problems: Problem[] = []) => json<Record<string, any>>("artifacts/export/health.json", problems);

/** Timestamps behind the freshness line shown in every page header. Null means the source file is absent or has no usable time. */
export function freshness() {
  const l = ledger();
  const newestForecast = l.forecasts.map((f) => String(f.generated_at ?? "")).filter(Boolean).sort().at(-1) ?? null;
  const lastCycle = (ops() as Ops | null)?.finished ?? null;
  const exports = ["prospective", "prospective_models", "health", "intelligence"]
    .map((n) => json<any>(`artifacts/export/${n}.json`)?.as_of).filter((x): x is string => typeof x === "string").sort();
  const lb = mtime("artifacts/export/leaderboard.json")?.toISOString();
  const paused = pausedLabs((ops() as any)?.labs);
  return { paused, newestForecast, lastCycle, newestExport: exports.at(-1) ?? lb ?? null };
}
