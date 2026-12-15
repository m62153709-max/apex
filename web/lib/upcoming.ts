/** Pure shaping of ledger and export records for the Upcoming, Players, Performance and Operations views. */

type Rec = Record<string, any>;
const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const obj = (v: unknown): v is Rec => !!v && typeof v === "object" && !Array.isArray(v);

export const isPlayer = (r: Rec) => r.kind === "player";
export const gameIdOf = (eventId: string) => String(eventId).replace(/:p[^:]*$/, "");
const newest = (a: Rec, b: Rec) => Date.parse(b.generated_at) - Date.parse(a.generated_at) || b.seq - a.seq;

export interface ModelP { name: string; p: number; role: "recorded" | "alternative" }
export interface Disagreement { points: ModelP[]; lo: number; hi: number; spread: number }

/** p(home) from the latest record of each model version, plus that record's factors.alternative_p_home. */
export function disagreement(latestByVersion: Rec[]): Disagreement | null {
  const points: ModelP[] = [];
  for (const r of latestByVersion) {
    const p = r.distribution?.p_home;
    if (num(p)) points.push({ name: String(r.model_version), p, role: "recorded" });
    const alt = obj(r.factors) ? r.factors.alternative_p_home : null;
    if (obj(alt)) for (const [k, v] of Object.entries(alt)) if (num(v)) points.push({ name: `${k} (${r.model_version})`, p: v, role: "alternative" });
  }
  if (!points.length) return null;
  const lo = Math.min(...points.map((x) => x.p)), hi = Math.max(...points.map((x) => x.p));
  return { points, lo, hi, spread: hi - lo };
}

export interface UpcomingEvent {
  eventId: string; sport: string; start: string; latest: Rec;
  vintages: Rec[]; versions: Rec[]; disagreement: Disagreement | null;
}

/** Game forecasts whose start is still in the future and that have no outcome, soonest first. */
export function groupUpcoming(forecasts: Rec[], outcomes: Rec[], now: number): UpcomingEvent[] {
  const done = new Set(outcomes.map((o) => o.event_id));
  const by = new Map<string, Rec[]>();
  for (const f of forecasts) {
    if (isPlayer(f) || done.has(f.event_id) || !(Date.parse(f.event_start) > now)) continue;
    by.set(f.event_id, [...(by.get(f.event_id) ?? []), f]);
  }
  return [...by].map(([eventId, rs]) => {
    const vintages = [...rs].sort(newest);
    const versions = [...new Map(vintages.map((r) => [r.model_version, r] as const).reverse()).values()].sort(newest);
    const latest = vintages[0];
    return { eventId, sport: String(latest.sport).toLowerCase(), start: latest.event_start, latest, vintages, versions, disagreement: disagreement(versions) };
  }).sort((a, b) => Date.parse(a.start) - Date.parse(b.start) || a.eventId.localeCompare(b.eventId));
}

const NFL: Record<string, string> = {
  ARI: "Cardinals", ATL: "Falcons", BAL: "Ravens", BUF: "Bills", CAR: "Panthers", CHI: "Bears", CIN: "Bengals", CLE: "Browns",
  DAL: "Cowboys", DEN: "Broncos", DET: "Lions", GB: "Packers", HOU: "Texans", IND: "Colts", JAX: "Jaguars", KC: "Chiefs",
  LA: "Rams", LAC: "Chargers", LV: "Raiders", MIA: "Dolphins", MIN: "Vikings", NE: "Patriots", NO: "Saints", NYG: "Giants",
  NYJ: "Jets", PHI: "Eagles", PIT: "Steelers", SEA: "Seahawks", SF: "49ers", TB: "Buccaneers", TEN: "Titans", WAS: "Commanders",
};

/** Names by which a news item may refer to either team of "Away at Home". */
export function teamTokens(sport: string, description: string): string[] {
  const teams = String(description).replace(/,.*$/, "").split(/\s+(?:at|vs\.?|@)\s+/i).map((t) => t.trim()).filter(Boolean);
  return teams.flatMap((t) => {
    if (sport === "nfl" && NFL[t]) return [NFL[t]];
    const w = t.split(/\s+/);
    const nick = t.endsWith("Trail Blazers") ? 2 : 1;
    return w.length > nick ? [t, w.slice(0, -nick).join(" "), w.slice(-nick).join(" ")] : [t];
  });
}

/**
 * An item naming a ledger event id in `event` attaches to that event only. Items without one are attached only when the
 * sport matches, their event time is within 90 minutes of the start, and the headline or source names one of the teams.
 */
export function matchIntel(e: { eventId: string; sport: string; start: string; latest: Rec }, items: Rec[]): Rec[] {
  const res = teamTokens(e.sport, e.latest.description).map((t) => new RegExp(`\\b${t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "i"));
  return items.filter((i) => i.event
    ? i.event === e.eventId
    : String(i.sport).toLowerCase() === e.sport && Math.abs(Date.parse(i.event_time) - Date.parse(e.start)) <= 90 * 60_000 &&
      res.some((re) => re.test(`${i.headline ?? ""} ${i.source ?? ""}`)));
}
/** Falls back to retrieval time when the source states no publication time. */
export const afterCutoff = (item: Rec, forecast: Rec) =>
  Date.parse(item.published_at ?? item.retrieved_at) > Date.parse(forecast.information_cutoff);

export const QUANTILES = [["q05", .05], ["q10", .1], ["q25", .25], ["q50", .5], ["q75", .75], ["q90", .9], ["q95", .95]] as const;
export const statsOf = (dist: Rec = {}): string[] => Object.keys(dist).filter((k) => obj(dist[k]) && num(dist[k].q50));

/** Latest vintage per player-event and model version. */
export function latestPlayers(forecasts: Rec[]): Rec[] {
  const by = new Map<string, Rec>();
  for (const f of forecasts.filter(isPlayer).sort(newest)) {
    const k = `${f.event_id}|${f.model_version}`;
    if (!by.has(k)) by.set(k, f);
  }
  return [...by.values()];
}

export function sampleNote(n: number): string | null {
  return n < 30 ? "too few to interpret" : n < 100 ? "small sample" : null;
}

export const STALE_HOURS = 24;
export function ageHours(iso: unknown, now: number): number | null {
  const t = Date.parse(String(iso));
  return Number.isNaN(t) ? null : (now - t) / 3_600_000;
}
export const isStale = (iso: unknown, now: number) => { const a = ageHours(iso, now); return a === null || a > STALE_HOURS; };
