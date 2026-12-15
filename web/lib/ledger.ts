/** Hash-chain verification and prospective scoring for artifacts/ledger/*.jsonl (mirrors apex/ledger.py). */
import { createHash } from "node:crypto";

export interface ChainStatus { ok: boolean; count: number; brokenAt: number | null; reason: string | null }
export interface LedgerRecord { seq: number; prev_hash: string; hash: string; [k: string]: any }

/**
 * Python hashes json.dumps(record_without_hash, sort_keys=True) and writes the record with the same serializer,
 * so the hashed bytes are the stored line minus the top-level "hash" member. Cutting that member out of the raw
 * text avoids re-serialising floats in JavaScript (which would differ, e.g. 1.0 vs 1).
 */
export function stripHash(line: string): string | null {
  let depth = 0;
  for (let i = 0; i < line.length; i++) {
    const c = line[i];
    if (c === '"') {
      let j = i + 1;
      while (j < line.length && line[j] !== '"') j += line[j] === "\\" ? 2 : 1;
      if (depth === 1 && line.slice(i, j + 1) === '"hash"' && line.slice(j + 1, j + 3) === ": ") {
        const m = /^"hash": "[0-9a-f]{64}"/.exec(line.slice(i));
        if (!m) return null;
        const end = i + m[0].length;
        if (line.slice(end, end + 2) === ", ") return line.slice(0, i) + line.slice(end + 2);
        return line.slice(0, i).replace(/, $/, "") + line.slice(end);
      }
      i = j;
    } else if (c === "{" || c === "[") depth++;
    else if (c === "}" || c === "]") depth--;
  }
  return null;
}

export function readLedger(text: string): { records: LedgerRecord[]; chain: ChainStatus } {
  const records: LedgerRecord[] = [];
  let prev = "0".repeat(64);
  let brokenAt: number | null = null, reason: string | null = null;
  const fail = (i: number, why: string) => { if (brokenAt === null) { brokenAt = i; reason = why; } };
  const lines = text.split("\n").filter((l) => l.trim() !== "");
  lines.forEach((line, i) => {
    let r: LedgerRecord;
    try { r = JSON.parse(line); } catch { fail(i, "line is not valid JSON"); return; }
    records.push(r);
    const body = stripHash(line);
    if (r.seq !== i) fail(i, "sequence number out of order");
    else if (r.prev_hash !== prev) fail(i, "previous-hash link does not match");
    else if (body === null || createHash("sha256").update(body).digest("hex") !== r.hash) fail(i, "record hash does not match content");
    prev = r.hash;
  });
  return { records, chain: { ok: brokenAt === null, count: lines.length, brokenAt, reason } };
}

const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

export interface Scored {
  pKey: string | null; p: number | null; y: 0 | 1 | null; brier: number | null; logLoss: number | null;
  marginPred: number | null; margin: number | null; marginError: number | null; cover90: boolean | null;
  totalPred: number | null; total: number | null;
}

/** Score one forecast against its outcome. Fields that cannot be derived unambiguously stay null. */
export function scoreForecast(dist: Record<string, unknown> = {}, outcome?: Record<string, unknown>): Scored {
  const o = outcome ?? {};
  const pKey = ["p_home", "p_a", "p_player_a", "p_p1"].find((k) => num(dist[k]) !== null) ?? null;
  const p = pKey ? num(dist[pKey]) : null;
  const hs = num(o.home_score), as = num(o.away_score);
  const margin = num(o.margin) ?? (hs !== null && as !== null ? hs - as : null);
  const total = num(o.total) ?? (hs !== null && as !== null ? hs + as : null);
  let y: 0 | 1 | null = null;
  if (pKey) {
    const flag = o[pKey.replace(/^p_/, "") + "_win"] ?? o[pKey.replace(/^p_/, "y_")];
    if (flag === 1 || flag === true) y = 1;
    else if (flag === 0 || flag === false) y = 0;
    else if (pKey === "p_home") {
      if (o.winner === "home") y = 1;
      else if (o.winner === "away") y = 0;
      else if (margin !== null && margin !== 0) y = margin > 0 ? 1 : 0;
    }
  }
  const marginPred = num(dist.margin_mean);
  const lo = num(dist.margin_q05), hi = num(dist.margin_q95), sd = num(dist.margin_sd);
  let cover90: boolean | null = null;
  if (margin !== null) {
    if (lo !== null && hi !== null) cover90 = margin >= lo && margin <= hi;
    else if (marginPred !== null && sd !== null) cover90 = Math.abs(margin - marginPred) <= 1.64485 * sd;
  }
  const clipped = p === null ? 0 : Math.min(1 - 1e-12, Math.max(1e-12, p));
  return {
    pKey, p, y,
    brier: p !== null && y !== null ? (p - y) ** 2 : null,
    logLoss: p !== null && y !== null ? -(y ? Math.log(clipped) : Math.log(1 - clipped)) : null,
    marginPred, margin,
    marginError: marginPred !== null && margin !== null ? marginPred - margin : null,
    cover90, totalPred: num(dist.total_mean), total,
  };
}

/** Wilson 95% interval, as in apex.metrics.calibration_bins. */
export function wilson(k: number, n: number) {
  const z = 1.959964, ph = k / n, den = 1 + (z * z) / n;
  const mid = (ph + (z * z) / (2 * n)) / den;
  const half = (z * Math.sqrt((ph * (1 - ph)) / n + (z * z) / (4 * n * n))) / den;
  return { freq: ph, lo: Math.max(0, mid - half), hi: Math.min(1, mid + half) };
}

export function calibrationBins(pairs: { p: number; y: number }[], nBins = 10) {
  const out = [];
  for (let b = 0; b < nBins; b++) {
    const m = pairs.filter((x) => Math.min(Math.floor(x.p * nBins), nBins - 1) === b);
    if (!m.length) continue;
    const w = wilson(m.reduce((s, x) => s + x.y, 0), m.length);
    out.push({ lo: b / nBins, hi: (b + 1) / nBins, n: m.length,
      mean_p: m.reduce((s, x) => s + x.p, 0) / m.length, freq: w.freq, freq_lo: w.lo, freq_hi: w.hi });
  }
  return out;
}
