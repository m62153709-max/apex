/** Pure shaping of artifacts/export/daily_report.json for the /daily page. Tolerates any malformed field. */
type Rec = Record<string, any>;
export const DAILY_STALE_HOURS = 12;
const num = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);

export type DailyState = "empty" | "invalid" | "insufficient" | "ok";
export interface DailyView { state: DailyState; ageHours: number | null; stale: boolean; reasons: string[]; forecasts: Rec[]; synthetic: boolean }

export function dailyView(rep: Rec | null | undefined, now: number): DailyView {
  if (!rep) return { state: "empty", ageHours: null, stale: true, reasons: [], forecasts: [], synthetic: false };
  const t = Date.parse(String(rep.generated_at));
  const ageHours = Number.isNaN(t) ? null : (now - t) / 3_600_000;
  const stale = ageHours === null || ageHours > DAILY_STALE_HOURS;
  const forecasts = Array.isArray(rep.forecasts) ? rep.forecasts.filter((f: unknown) => f && typeof f === "object") : [];
  const reasons = Array.isArray(rep.status_reasons) ? rep.status_reasons.map(String) : [];
  const synthetic = rep.synthetic === true;
  if (rep.status !== "ok" && rep.status !== "insufficient_evidence") return { state: "invalid", ageHours, stale, reasons, forecasts: [], synthetic };
  // A report that claims ok but carries no forecasts is shown as insufficient, never as an empty success.
  return { state: rep.status === "ok" && forecasts.length ? "ok" : "insufficient", ageHours, stale, reasons, forecasts: rep.status === "ok" ? forecasts : [], synthetic };
}

/** Interval as fractions of a 0..1 axis for drawing; null unless two ordered numbers. */
export function intervalSpan(iv: unknown): { lo: number; hi: number } | null {
  if (!Array.isArray(iv) || iv.length !== 2 || !num(iv[0]) || !num(iv[1]) || iv[0] > iv[1]) return null;
  return { lo: Math.max(0, iv[0]), hi: Math.min(1, iv[1]) };
}

/** True when the language of the prospective sample must carry "too few to judge" (n below the report's threshold). */
export const tooFew = (n: unknown, threshold = 50) => !num(n) || n < threshold;
