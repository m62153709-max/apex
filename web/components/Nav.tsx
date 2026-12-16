"use client";
import Link from "next/link";
import { usePathname, useRouter } from "next/navigation";
import { useEffect, useState } from "react";

export const SECTIONS = [
  ["/", "Command Center"], ["/daily", "Daily NBA Report"], ["/upcoming", "Upcoming"], ["/players", "Player Distributions"], ["/sports", "Sports Intelligence"],
  ["/models", "Model Laboratory"], ["/compare", "Model Comparison"], ["/prospective", "Prospective Models"], ["/forecasts", "Forecast Performance"],
  ["/simulate", "Simulation Studio"], ["/intelligence", "Intelligence Feed"], ["/archive", "Research Archive"], ["/operations", "Operations"],
] as const;

/** Section hotkeys in rail order: 1-9, 0, then -, = and backslash. */
export const KEYS = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "-", "=", "\\"];

export default function Nav() {
  const path = usePathname();
  const router = useRouter();
  const [help, setHelp] = useState(false);
  const [menu, setMenu] = useState(false);
  useEffect(() => setMenu(false), [path]);
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement;
      if (e.metaKey || e.ctrlKey || e.altKey || /^(INPUT|SELECT|TEXTAREA)$/.test(t.tagName)) return;
      const i = KEYS.indexOf(e.key);
      if (i >= 0 && SECTIONS[i]) router.push(SECTIONS[i][0]);
      else if (e.key === "r") router.refresh();
      else if (e.key === "?") setHelp((h) => !h);
      else if (e.key === "Escape") setHelp(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [router]);
  return (
    <nav className="rail" aria-label="Sections">
      <div className="rail-top">
        <Link href="/" className="brand">APEX<span>Intelligence Terminal</span></Link>
        <button type="button" className="menu-btn" onClick={() => setMenu((m) => !m)} aria-expanded={menu} aria-controls="sections">{menu ? "Close" : "Menu"}</button>
      </div>
      <ol id="sections" className={menu ? "open" : undefined}>
        {SECTIONS.map(([href, label], i) => {
          const on = href === "/" ? path === "/" : path.startsWith(href);
          return <li key={href}><Link href={href} aria-current={on ? "page" : undefined}><kbd>{KEYS[i] ?? "·"}</kbd>{label}</Link></li>;
        })}
      </ol>
      <button type="button" onClick={() => setHelp((h) => !h)} aria-expanded={help}><kbd>?</kbd>Keys</button>
      {help && <p className="keys">1–9, 0, -, = sections in rail order<br />r reload data<br />Tab / Shift-Tab move focus<br />Esc close</p>}
      <p className="rail-note">Research outputs only. No betting advice.</p>
    </nav>
  );
}
