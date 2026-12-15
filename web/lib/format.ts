export const DASH = "—";
export const isNum = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
export const fx = (v: unknown, d = 4) => (isNum(v) ? v.toFixed(d) : DASH);
export const signed = (v: unknown, d = 4) => (isNum(v) ? (v > 0 ? "+" : "") + v.toFixed(d) : DASH);
export const pct = (v: unknown, d = 1) => (isNum(v) ? (v * 100).toFixed(d) + "%" : DASH);
export const int = (v: unknown) => (isNum(v) ? Math.round(v).toLocaleString("en-US") : typeof v === "string" && v ? v : DASH);
export const bytes = (v: number) => (v >= 1e9 ? (v / 1e9).toFixed(2) + " GB" : v >= 1e6 ? (v / 1e6).toFixed(1) + " MB" : (v / 1e3).toFixed(0) + " kB");
/** Timestamps are always shown in UTC so the server's locale cannot shift them. */
export function when(v: unknown, time = true): string {
  if (!v) return DASH;
  const s = v instanceof Date ? v.toISOString() : String(v);
  const d = new Date(s);
  if (Number.isNaN(d.getTime())) return s;
  const iso = d.toISOString();
  return time && s.length > 10 ? `${iso.slice(0, 10)} ${iso.slice(11, 16)}Z` : iso.slice(0, 10);
}
export function show(v: unknown): string {
  if (v === null || v === undefined || v === "") return DASH;
  if (typeof v === "number") return Number.isInteger(v) ? v.toLocaleString("en-US") : String(+v.toPrecision(5));
  if (typeof v === "string") return v;
  if (typeof v === "boolean") return v ? "yes" : "no";
  if (Array.isArray(v)) return v.map(show).join("; ");
  return Object.entries(v as object).map(([k, x]) => `${k}: ${show(x)}`).join(", ");
}

export interface Verdict { text: string; tone: "good" | "bad" | "flat" | "none" }
/** Δ = primary − baseline loss (negative is better); only CIs excluding zero (by date, and by week where computed) count as a difference. */
export function verdict(delta: any): Verdict {
  if (!delta || !Array.isArray(delta.ci95)) return { text: "no test comparison", tone: "none" };
  const [lo, hi] = delta.ci95, week = delta.ci95_week;
  const weekCrossesZero = Array.isArray(week) && week[0] <= 0 && week[1] >= 0;
  if ((hi < 0 || lo > 0) && weekCrossesZero) return { text: "not robust to week clustering", tone: "flat" };
  if (hi < 0) return { text: "beats baseline", tone: "good" };
  if (lo > 0) return { text: "worse than baseline", tone: "bad" };
  return { text: "not distinguishable", tone: "flat" };
}
