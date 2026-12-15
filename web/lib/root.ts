/** Where the terminal reads its data from, and whether that data is the synthetic demonstration set. No app imports: unit-testable. */
import fs from "node:fs";
import path from "node:path";

export const DEMO_BANNER = "SYNTHETIC DEMONSTRATION DATA - not real forecasts";
export interface RootInfo { root: string; demo: boolean }
export type Env = Record<string, string | undefined>;

const TRUE = new Set(["1", "true", "yes", "on"]);
/** APEX_DEMO=1 reads APEX_DATA_DIR (default ../examples/demo_data); otherwise APEX_ROOT (default the repository root). */
export function resolveRoot(env: Env, cwd: string): RootInfo {
  const demo = TRUE.has(String(env.APEX_DEMO ?? "").trim().toLowerCase());
  if (demo) return { root: path.resolve(cwd, env.APEX_DATA_DIR || path.join("..", "examples", "demo_data")), demo };
  return { root: path.resolve(cwd, env.APEX_ROOT || ".."), demo };
}

export interface DemoManifest { synthetic?: boolean; banner?: string; reference_time?: string; seed?: number; generator?: string; note?: string }
export function readDemoManifest(root: string): DemoManifest | null {
  try {
    const m = JSON.parse(fs.readFileSync(path.join(root, "DEMO_MANIFEST.json"), "utf8"));
    return m && typeof m === "object" && !Array.isArray(m) ? m : null;
  } catch { return null; }
}

/** Demo mode freezes the clock at the manifest's reference time so synthetic "upcoming" events never expire. */
export function clockFor(info: RootInfo, real: number = Date.now()): number {
  if (!info.demo) return real;
  const t = Date.parse(String(readDemoManifest(info.root)?.reference_time ?? ""));
  return Number.isNaN(t) ? real : t;
}
