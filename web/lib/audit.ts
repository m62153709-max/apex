/** Pure audit-status tallies for the Research Archive. Only an audit record can make a result Validated or Replicated. */
import { auditBadge, type BadgeKind } from "./status.ts";

export interface Auditable { sport?: string; status?: string; audit?: unknown }
export const KINDS: BadgeKind[] = ["validated", "replicated", "inconclusive", "rejected", "preliminary"];
export interface AuditRow { sport: string; total: number; audited: number; unaudited: number; byKind: Record<BadgeKind, number> }

const blank = (): Record<BadgeKind, number> => ({ validated: 0, replicated: 0, inconclusive: 0, rejected: 0, preliminary: 0, hypothetical: 0 });

export function auditSummary(rows: Auditable[]): { total: AuditRow; bySport: AuditRow[] } {
  const bySport = new Map<string, AuditRow>();
  const mk = (sport: string): AuditRow => ({ sport, total: 0, audited: 0, unaudited: 0, byKind: blank() });
  const total = mk("all sports");
  for (const e of rows) {
    const key = String(e.sport ?? "unknown").toLowerCase();
    const row = bySport.get(key) ?? mk(key);
    bySport.set(key, row);
    const audited = !!e.audit;
    const kind = auditBadge(e.status, audited).kind;
    for (const r of [row, total]) { r.total++; r[audited ? "audited" : "unaudited"]++; r.byKind[kind]++; }
  }
  return { total, bySport: [...bySport.values()].sort((a, b) => a.sport.localeCompare(b.sport)) };
}
