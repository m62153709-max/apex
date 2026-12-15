/** Evidence class of a model or result. Only an audit record can make something Validated or Replicated. */
export type BadgeKind = "validated" | "replicated" | "preliminary" | "inconclusive" | "rejected" | "hypothetical";
export interface Badge { kind: BadgeKind; label: string }

export function auditBadge(status: string | null | undefined, audited: boolean): Badge {
  const note = audited ? "audited" : "unaudited";
  if (status === "Validated" && audited) return { kind: "validated", label: "Validated" };
  if (status === "Replicated" && audited) return { kind: "replicated", label: "Replicated" };
  if (status === "Rejected") return { kind: "rejected", label: `Rejected · ${note}` };
  if (status === "Inconclusive") return { kind: "inconclusive", label: `Inconclusive · ${note}` };
  return { kind: "preliminary", label: `Preliminary · ${note}` };
}

/** A ledger experiment_id may name several experiments ("BB-E06", "BB-E06+INT-E01"). */
export const experimentIds = (s: unknown): string[] => [...new Set(String(s ?? "").match(/[A-Z]+-E\d+/g) ?? [])];
