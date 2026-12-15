"use client";
import { useDeferredValue, useMemo, useState, type ReactNode } from "react";
import { Convergence, Distribution } from "@/components/charts";
import { histogram, marginParams, simulateMargin, type MarginSim, type MarginScenario } from "@/lib/sim/margin";
import { matchExact, simulateMatch, tourSpw, type TennisSim } from "@/lib/sim/tennis";
import { runMeans, runsExact, simulateRuns, type RunsSim, type RunsScenario } from "@/lib/sim/runs";

const pc = (v: number) => (v * 100).toFixed(1) + "%";
const pts = (v: number) => (v > 0 ? "+" : "") + (v * 100).toFixed(1) + " pts";
const fin = (...v: unknown[]) => v.every((x) => typeof x === "number" && Number.isFinite(x));
const DRAWS = [10_000, 50_000, 200_000];

/** Returns why an exported simulator cannot be used, or null. */
function invalid(sim: any): string | null {
  if (sim.kind === "margin") {
    if (!(sim.teams?.length >= 2) || !sim.teams.every((t: any) => fin(t.rating))) return "needs at least two teams with numeric ratings";
    if (!fin(sim.home_adv, sim.sigma_margin, sim.total_mean, sim.sigma_total) || !(sim.sigma_margin > 0)) return "home_adv, sigma_margin, total_mean or sigma_total missing";
  } else if (sim.kind === "tennis") {
    if (!(sim.players?.length >= 2) || !sim.surfaces?.length || !sim.tour_spw) return "needs surfaces, tour_spw and at least two players";
  } else if (sim.kind === "runs") {
    if (!(sim.teams?.length >= 2) || !fin(sim.base_runs, sim.home_mult, sim.dispersion_r, sim.temp_coef, sim.wind_out_coef) || !(sim.dispersion_r > 0))
      return "needs at least two teams and the run-model coefficients";
  } else return `unknown kind "${sim.kind}"`;
  return null;
}

export default function Studio({ sim }: { sim: any }) {
  const why = invalid(sim);
  if (why) return <div className="notice bad" role="alert"><b>Exported simulator is not usable:</b> {why}.</div>;
  if (sim.kind === "margin") return <Margin sim={{ adjustments: [], players: [], ...sim }} />;
  if (sim.kind === "tennis") return <Tennis sim={sim} />;
  return <Runs sim={{ starters: [], parks: [], ...sim }} />;
}

/* ---------- shared controls ---------- */
function Select({ label, value, onChange, options }: { label: string; value: string; onChange: (v: string) => void; options: [string, string][] }) {
  return (
    <label className="field"><span>{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)}>{options.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select>
    </label>
  );
}
function Slider({ label, unit, value, min, max, step, onChange, children }: { label: string; unit?: string; value: number; min: number; max: number; step: number; onChange: (v: number) => void; children?: ReactNode }) {
  return (
    <label className="field">
      <span>{label}<output>{value}{unit ? ` ${unit}` : ""}</output></span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => onChange(Number(e.target.value))} />
      {children && <small>{children}</small>}
    </label>
  );
}
function Evidence({ level }: { level?: string }) {
  const tone = level === "validated" ? "good" : level === "estimated" ? "info" : "warn";
  const icon = { good: "●", info: "◐", warn: "▲" }[tone];
  return <span className={`tag ${tone}`}><i aria-hidden>{icon}</i>evidence: {level || "not stated in export"}</span>;
}
function MonteCarlo({ n, setN, seed, setSeed }: { n: number; setN: (v: number) => void; seed: number; setSeed: (v: number) => void }) {
  return (
    <fieldset>
      <legend>Monte Carlo</legend>
      <Select label="Draws" value={String(n)} onChange={(v) => setN(Number(v))} options={DRAWS.map((d) => [String(d), d.toLocaleString("en-US")])} />
      <label className="field"><span>Seed (same seed, same result)</span>
        <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value) || 0)} />
      </label>
    </fieldset>
  );
}
function Compare({ rows }: { rows: [string, string, string, string?][] }) {
  return (
    <div className="scroll">
      <table>
        <thead><tr><th>Quantity</th><th className="num">Baseline</th><th className="num">Scenario</th><th className="num">Change</th></tr></thead>
        <tbody>{rows.map((r) => <tr key={r[0]}><td>{r[0]}</td><td className="num">{r[1]}</td><td className="num">{r[2]}</td><td className="num">{r[3] ?? ""}</td></tr>)}</tbody>
      </table>
    </div>
  );
}
function Panel({ title, aside, children }: { title: string; aside?: string; children: ReactNode }) {
  return <section className="block"><div className="block-head"><h2>{title}</h2><span className="aside">HYPOTHETICAL SCENARIO{aside ? ` · ${aside}` : ""}</span></div>{children}</section>;
}
const se = (p: { est: number; se: number }, n: number) => `${pc(p.est)} ± ${(p.se * 100).toFixed(2)} pts (MC standard error, n=${n.toLocaleString("en-US")})`;

/* ---------- margin ---------- */
function Margin({ sim }: { sim: MarginSim }) {
  const teams = [...sim.teams].sort((a, b) => a.name.localeCompare(b.name));
  const defaults = Object.fromEntries(sim.adjustments.map((a) => [a.key, a.default]));
  const [home, setHome] = useState(teams[0].id);
  const [away, setAway] = useState(teams[1].id);
  const [neutral, setNeutral] = useState(false);
  const [values, setValues] = useState<Record<string, number>>(defaults);
  const [out, setOut] = useState<string[]>([]);
  const [n, setN] = useState(DRAWS[1]);
  const [seed, setSeed] = useState(20261213);
  const scenario: MarginScenario = useDeferredValue(useMemo(() => ({ home, away, neutral, values, out }), [home, away, neutral, values, out]));

  const r = useMemo(() => {
    const base = marginParams(sim, { ...scenario, values: defaults, out: [] });
    const scen = marginParams(sim, scenario);
    const a = simulateMargin(base.margin, base.sigmaMargin, n, seed);
    const b = simulateMargin(scen.margin, scen.sigmaMargin, n, seed);
    const sd = scen.sigmaMargin;
    const w = Math.max(1, Math.ceil((7 * sd) / 44));
    const lo = Math.floor((Math.min(base.margin, scen.margin) - 3.3 * sd) / w) * w;
    const hi = Math.ceil((Math.max(base.margin, scen.margin) + 3.3 * sd) / w) * w;
    const bins = (hi - lo) / w;
    return { base, scen, b, lo, w, bins, hA: histogram(a.draws, lo, hi, bins), hB: histogram(b.draws, lo, hi, bins), pa: a.convergence.at(-1)!, pb: b.convergence.at(-1)! };
  }, [sim, scenario, n, seed]); // eslint-disable-line react-hooks/exhaustive-deps

  const name = (id: string) => sim.teams.find((t) => t.id === id)?.name ?? id;
  const roster = sim.players.filter((p) => p.team === home || p.team === away);
  const same = home === away;
  const opts = teams.map((t) => [t.id, t.name] as [string, string]);
  const pick = (set: (v: string) => void) => (v: string) => { set(v); setOut([]); };

  return (
    <div className="studio">
      <div className="controls">
        <fieldset>
          <legend>Matchup</legend>
          <Select label="Home" value={home} onChange={pick(setHome)} options={opts} />
          <Select label="Away" value={away} onChange={pick(setAway)} options={opts} />
          <label className="check"><input type="checkbox" checked={neutral} onChange={(e) => setNeutral(e.target.checked)} />Neutral site (no home advantage)</label>
        </fieldset>
        <fieldset>
          <legend>Adjustments</legend>
          {sim.adjustments.length === 0 && <p className="muted">The export defines none.</p>}
          {sim.adjustments.map((a) => (
            <Slider key={a.key} label={a.label} unit={a.unit} min={a.min} max={a.max} step={a.step} value={values[a.key] ?? a.default} onChange={(v) => setValues({ ...values, [a.key]: v })}>
              <Evidence level={a.evidence} /><br />margin {a.coef_margin} / total {a.coef_total} per unit. {a.note}
            </Slider>
          ))}
          <button type="button" className="plain" onClick={() => { setValues(defaults); setOut([]); }}>Reset scenario</button>
        </fieldset>
        <fieldset>
          <legend>Unavailable players</legend>
          {roster.length === 0 && <p className="muted">No player impacts exported for these teams.</p>}
          {roster.map((p) => (
            <label key={p.id} className="check">
              <input type="checkbox" checked={out.includes(p.id)} onChange={(e) => setOut(e.target.checked ? [...out, p.id] : out.filter((x) => x !== p.id))} />
              <span>{p.name} ({name(p.team)}), {p.margin_impact} pts<br /><Evidence level={p.evidence} /></span>
            </label>
          ))}
        </fieldset>
        <MonteCarlo n={n} setN={setN} seed={seed} setSeed={setSeed} />
      </div>

      <div>
        {same ? <div className="notice warn">Choose two different teams.</div> : (
          <>
            <Panel title={`${name(away)} at ${name(home)}${neutral ? " (neutral site)" : ""}`}>
              <Compare rows={[
                ["P(home win), exact", pc(r.base.pHome), pc(r.scen.pHome), pts(r.scen.pHome - r.base.pHome)],
                ["P(home win), Monte Carlo", pc(r.pa.est), pc(r.pb.est), pts(r.pb.est - r.pa.est)],
                ["Mean margin (home − away)", r.base.margin.toFixed(2), r.scen.margin.toFixed(2), (r.scen.margin - r.base.margin).toFixed(2)],
                ["Mean total", r.base.total.toFixed(1), r.scen.total.toFixed(1), (r.scen.total - r.base.total).toFixed(1)],
                ["Implied score (home – away)", `${((r.base.total + r.base.margin) / 2).toFixed(1)} – ${((r.base.total - r.base.margin) / 2).toFixed(1)}`, `${((r.scen.total + r.scen.margin) / 2).toFixed(1)} – ${((r.scen.total - r.scen.margin) / 2).toFixed(1)}`],
                ["Margin 90% interval", `${(r.base.margin - 1.645 * r.base.sigmaMargin).toFixed(1)} to ${(r.base.margin + 1.645 * r.base.sigmaMargin).toFixed(1)}`, `${(r.scen.margin - 1.645 * r.scen.sigmaMargin).toFixed(1)} to ${(r.scen.margin + 1.645 * r.scen.sigmaMargin).toFixed(1)}`],
              ]} />
              <p className="muted">Baseline: all adjustments at their exported defaults, all players available. Margin and total are modelled as Gaussian (sd {sim.sigma_margin} and {sim.sigma_total}); integer scores and ties are not modelled. Intervals reflect game-to-game variance only, not uncertainty in the ratings or coefficients.</p>
            </Panel>
            <Panel title="Margin distribution" aside="Monte Carlo">
              <Distribution title="home minus away margin (dashed line: zero)" markAt={-r.lo / r.w} labels={Array.from({ length: r.bins }, (_, i) => String(Math.round(r.lo + i * r.w + r.w / 2)))} series={[{ name: "baseline", values: r.hA }, { name: "scenario", values: r.hB }]} />
            </Panel>
            <Panel title="Convergence" aside={se(r.pb, n)}>
              <Convergence points={r.b.convergence} exact={r.scen.pHome} label="scenario P(home win)" />
            </Panel>
          </>
        )}
      </div>
    </div>
  );
}

/* ---------- tennis ---------- */
function Tennis({ sim }: { sim: TennisSim }) {
  const tours = [...new Set(sim.players.map((p) => p.tour))];
  const [tour, setTour] = useState(tours[0]);
  const pool = useMemo(() => sim.players.filter((p) => p.tour === tour).sort((a, b) => a.name.localeCompare(b.name)), [sim, tour]);
  const [an, setA] = useState<string>("");
  const [bn, setB] = useState<string>("");
  const A = pool.find((p) => p.name === an) ?? pool[0];
  const B = pool.find((p) => p.name === bn) ?? pool.find((p) => p !== A);
  const [surface, setSurface] = useState(sim.surfaces[0]);
  const [scSurface, setScSurface] = useState<string>("");
  const [shiftA, setShiftA] = useState(0);
  const [shiftB, setShiftB] = useState(0);
  const [bestOf, setBestOf] = useState<3 | 5>(3);
  const [finalTb, setFinalTb] = useState(7);
  const [n, setN] = useState(DRAWS[0]);
  const [seed, setSeed] = useState(20261213);
  const inputs = useDeferredValue(useMemo(() => ({ A, B, surface, scSurface: scSurface || surface, shiftA, shiftB, bestOf, finalTb }), [A, B, surface, scSurface, shiftA, shiftB, bestOf, finalTb]));

  const r = useMemo(() => {
    const { A, B } = inputs;
    if (!A || !B) return null;
    const probs = (s: string, dA: number, dB: number) => {
      const t = tourSpw(sim, A.tour, s);
      const v = [A.serve?.[s], A.return?.[s], B.serve?.[s], B.return?.[s]];
      if (t === null || !fin(...v)) return null;
      const clamp = (p: number) => Math.min(0.99, Math.max(0.01, p));
      const rawA = t + A.serve[s] - B.return[s] + dA / 100, rawB = t + B.serve[s] - A.return[s] + dB / 100;
      return { pa: clamp(rawA), pb: clamp(rawB), clamped: rawA !== clamp(rawA) || rawB !== clamp(rawB) };
    };
    const base = probs(inputs.surface, 0, 0), scen = probs(inputs.scSurface, inputs.shiftA, inputs.shiftB);
    if (!base || !scen) return null;
    const run = (p: { pa: number; pb: number }) => matchExact(p.pa, p.pb, inputs.bestOf, inputs.finalTb);
    const mc = simulateMatch(scen.pa, scen.pb, inputs.bestOf, n, seed, inputs.finalTb);
    return { base, scen, a: run(base), b: run(scen), mc };
  }, [sim, inputs, n, seed]);

  const opts = pool.map((p) => [p.name, p.name] as [string, string]);
  const surf = sim.surfaces.map((s) => [s, s] as [string, string]);
  const meanGames = (d: { games: number; p: number }[]) => d.reduce((t, x) => t + x.games * x.p, 0);

  return (
    <div className="studio">
      <div className="controls">
        <fieldset>
          <legend>Matchup</legend>
          {tours.length > 1 && <Select label="Tour" value={tour} onChange={(v) => { setTour(v); setA(""); setB(""); }} options={tours.map((t) => [t, t])} />}
          <Select label="Player A" value={A?.name ?? ""} onChange={setA} options={opts} />
          <Select label="Player B" value={B?.name ?? ""} onChange={setB} options={opts} />
          <Select label="Surface" value={surface} onChange={setSurface} options={surf} />
          <Select label="Format" value={String(bestOf)} onChange={(v) => setBestOf(Number(v) as 3 | 5)} options={[["3", "best of 3"], ["5", "best of 5"]]} />
          <Select label="Deciding-set tiebreak" value={String(finalTb)} onChange={(v) => setFinalTb(Number(v))} options={[["7", "first to 7"], ["10", "first to 10"]]} />
        </fieldset>
        <fieldset>
          <legend>Scenario</legend>
          <Select label="Scenario surface" value={scSurface || surface} onChange={setScSurface} options={surf} />
          <Slider label={`${A?.name ?? "A"} serve shift`} unit="pts" min={-10} max={10} step={0.5} value={shiftA} onChange={setShiftA}><Evidence level="assumption" /><br />your input, not estimated</Slider>
          <Slider label={`${B?.name ?? "B"} serve shift`} unit="pts" min={-10} max={10} step={0.5} value={shiftB} onChange={setShiftB}><Evidence level="assumption" /><br />your input, not estimated</Slider>
          <button type="button" className="plain" onClick={() => { setShiftA(0); setShiftB(0); setScSurface(""); }}>Reset scenario</button>
        </fieldset>
        <MonteCarlo n={n} setN={setN} seed={seed} setSeed={setSeed} />
      </div>

      <div>
        {!B || A === B ? <div className="notice warn">Choose two different players from the same tour.</div>
          : !r ? <div className="notice warn">The export lacks serve, return or tour values for these players on this surface.</div> : (
            <>
              <Panel title={`${A!.name} (A) v ${B.name} (B)`} aside="exact Markov chain">
                {(r.base.clamped || r.scen.clamped) && <div className="notice warn">A serve-point probability fell outside 1–99% and was clipped.</div>}
                <Compare rows={[
                  ["P(A wins match)", pc(r.a.pMatch), pc(r.b.pMatch), pts(r.b.pMatch - r.a.pMatch)],
                  ["P(A wins a set)", pc(r.a.pSet), pc(r.b.pSet), pts(r.b.pSet - r.a.pSet)],
                  ["A wins point on serve", pc(r.base.pa), pc(r.scen.pa), pts(r.scen.pa - r.base.pa)],
                  ["B wins point on serve", pc(r.base.pb), pc(r.scen.pb), pts(r.scen.pb - r.base.pb)],
                  ["A holds serve", pc(r.a.holdA), pc(r.b.holdA), pts(r.b.holdA - r.a.holdA)],
                  ["B holds serve", pc(r.a.holdB), pc(r.b.holdB), pts(r.b.holdB - r.a.holdB)],
                  ["Set reaches a tiebreak", pc(r.a.pTiebreak), pc(r.b.pTiebreak), pts(r.b.pTiebreak - r.a.pTiebreak)],
                  ["Expected total games", meanGames(r.a.totalGames).toFixed(2), meanGames(r.b.totalGames).toFixed(2), (meanGames(r.b.totalGames) - meanGames(r.a.totalGames)).toFixed(2)],
                ]} />
                <p className="muted">Assumes every point on a given serve is independent with constant probability; A serves first (affects game totals only). Parameter uncertainty is not included.</p>
              </Panel>
              <Panel title="Set score" aside="A–B">
                <Distribution title="match score in sets" tickEvery={1} labels={r.a.setScores.map((s) => s.score)} series={[{ name: "baseline", values: r.a.setScores.map((s) => s.p) }, { name: "scenario", values: r.b.setScores.map((s) => s.p) }]} />
              </Panel>
              <Panel title="Total games">
                {(() => {
                  const all = [...r.a.totalGames, ...r.b.totalGames].map((x) => x.games);
                  const lo = Math.min(...all), labels = Array.from({ length: Math.max(...all) - lo + 1 }, (_, i) => lo + i);
                  const vals = (d: { games: number; p: number }[]) => labels.map((g) => d.find((x) => x.games === g)?.p ?? 0);
                  return <Distribution title="games in match" labels={labels.map(String)} series={[{ name: "baseline", values: vals(r.a.totalGames) }, { name: "scenario", values: vals(r.b.totalGames) }]} />;
                })()}
              </Panel>
              <Panel title="Convergence: point-by-point simulation against exact" aside={se(r.mc.at(-1)!, n)}>
                <Convergence points={r.mc} exact={r.b.pMatch} label="scenario P(A wins match)" />
              </Panel>
            </>
          )}
      </div>
    </div>
  );
}

/* ---------- runs ---------- */
function Runs({ sim }: { sim: RunsSim }) {
  const teams = [...sim.teams].sort((a, b) => a.name.localeCompare(b.name));
  const [home, setHome] = useState(teams[0].id);
  const [away, setAway] = useState(teams[1].id);
  const [homeStarter, setHS] = useState("");
  const [awayStarter, setAS] = useState("");
  const [park, setPark] = useState("");
  const [tempF, setTemp] = useState(70);
  const [windOut, setWind] = useState(0);
  const [n, setN] = useState(DRAWS[1]);
  const [seed, setSeed] = useState(20261213);
  const sc: RunsScenario = useDeferredValue(useMemo(() => ({ home, away, homeStarter, awayStarter, park, tempF, windOut }), [home, away, homeStarter, awayStarter, park, tempF, windOut]));

  const r = useMemo(() => {
    const ref = { ...sc, homeStarter: "", awayStarter: "", park: "", tempF: 70, windOut: 0 };
    const mb = runMeans(sim, ref), ms = runMeans(sim, sc);
    return { mb, ms, a: runsExact(mb.home, mb.away, sim.dispersion_r), b: runsExact(ms.home, ms.away, sim.dispersion_r), mc: simulateRuns(ms.home, ms.away, sim.dispersion_r, n, seed) };
  }, [sim, sc, n, seed]);

  const name = (id: string) => sim.teams.find((t) => t.id === id)?.name ?? id;
  const starters = (team: string): [string, string][] => [["", "not specified (×1.0)"], ...sim.starters.filter((s) => s.team === team).map((s) => [s.name, `${s.name} (×${s.run_mult.toFixed(3)})`] as [string, string])];
  const opts = teams.map((t) => [t.id, t.name] as [string, string]);
  const trim = (v: number[], k: number) => [...v.slice(0, k), v.slice(k).reduce((a, b) => a + b, 0)];
  const lab = (k: number) => [...Array.from({ length: k }, (_, i) => String(i)), `${k}+`];

  return (
    <div className="studio">
      <div className="controls">
        <fieldset>
          <legend>Matchup</legend>
          <Select label="Home" value={home} onChange={(v) => { setHome(v); setHS(""); }} options={opts} />
          <Select label="Away" value={away} onChange={(v) => { setAway(v); setAS(""); }} options={opts} />
        </fieldset>
        <fieldset>
          <legend>Scenario</legend>
          <Select label="Home starter" value={homeStarter} onChange={setHS} options={starters(home)} />
          <Select label="Away starter" value={awayStarter} onChange={setAS} options={starters(away)} />
          <Select label="Park" value={park} onChange={setPark} options={[["", "neutral (×1.0)"], ...sim.parks.map((p) => [p.name, `${p.name} (×${p.factor.toFixed(3)})`] as [string, string])]} />
          <Slider label="Temperature" unit="°F" min={30} max={110} step={1} value={tempF} onChange={setTemp}><Evidence /><br />coefficient {sim.temp_coef} per °F on log runs</Slider>
          <Slider label="Wind blowing out" unit="mph" min={-25} max={25} step={1} value={windOut} onChange={setWind}><Evidence /><br />coefficient {sim.wind_out_coef} per mph on log runs; negative blows in</Slider>
          <button type="button" className="plain" onClick={() => { setHS(""); setAS(""); setPark(""); setTemp(70); setWind(0); }}>Reset scenario</button>
        </fieldset>
        <MonteCarlo n={n} setN={setN} seed={seed} setSeed={setSeed} />
      </div>

      <div>
        {home === away ? <div className="notice warn">Choose two different teams.</div> : (
          <>
            <Panel title={`${name(away)} at ${name(home)}`} aside="exact distribution">
              <Compare rows={[
                ["P(home win), ties split", pc(r.a.pHome), pc(r.b.pHome), pts(r.b.pHome - r.a.pHome)],
                ["P(tied after regulation)", pc(r.a.pTie), pc(r.b.pTie), pts(r.b.pTie - r.a.pTie)],
                ["Expected home runs", r.mb.home.toFixed(2), r.ms.home.toFixed(2), (r.ms.home - r.mb.home).toFixed(2)],
                ["Expected away runs", r.mb.away.toFixed(2), r.ms.away.toFixed(2), (r.ms.away - r.mb.away).toFixed(2)],
                ["Expected total", (r.mb.home + r.mb.away).toFixed(2), (r.ms.home + r.ms.away).toFixed(2), (r.ms.home + r.ms.away - r.mb.home - r.mb.away).toFixed(2)],
              ]} />
              <p className="muted">Baseline: same teams, starters unspecified, neutral park, 70 °F, no wind. Team scores are independent negative binomials (dispersion {sim.dispersion_r}); extra innings are not modelled, so ties are split in proportion to decided results.</p>
            </Panel>
            <Panel title="Total runs">
              <Distribution title="runs by both teams" tickEvery={2} labels={lab(24)} series={[{ name: "baseline", values: trim(r.a.total, 24) }, { name: "scenario", values: trim(r.b.total, 24) }]} />
            </Panel>
            <Panel title={`${name(home)} runs`}>
              <Distribution title="home runs scored" tickEvery={1} labels={lab(14)} series={[{ name: "baseline", values: trim(r.a.home, 14) }, { name: "scenario", values: trim(r.b.home, 14) }]} />
            </Panel>
            <Panel title={`${name(away)} runs`}>
              <Distribution title="away runs scored" tickEvery={1} labels={lab(14)} series={[{ name: "baseline", values: trim(r.a.away, 14) }, { name: "scenario", values: trim(r.b.away, 14) }]} />
            </Panel>
            <Panel title="Convergence: gamma–Poisson simulation against exact" aside={se(r.mc.at(-1)!, n)}>
              <Convergence points={r.mc} exact={r.b.pHome} label="scenario P(home win)" />
            </Panel>
          </>
        )}
      </div>
    </div>
  );
}
