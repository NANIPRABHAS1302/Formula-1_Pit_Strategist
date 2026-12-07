"use client";

import { useEffect, useMemo, useState } from "react";
import { AlertTriangle, CloudRain, Play, ShieldAlert, Sliders, Wind } from "lucide-react";
import { api } from "@/lib/api";
import type {
  CircuitSpec,
  DryCompound,
  RainfallMode,
  RegEra,
  StrategyComparisonResponse,
  WhatIfResponse,
} from "@/lib/types";
import { KpiCard } from "@/components/KpiCard";
import { StintTimeline } from "@/components/StintTimeline";
import { DegradationChart } from "@/components/DegradationChart";
import { TyreBadge } from "@/components/TyreBadge";

export default function StrategyLabPage() {
  const [circuits, setCircuits] = useState<CircuitSpec[]>([]);
  const [circuit, setCircuit] = useState("singapore");
  const [startCompound, setStartCompound] = useState<DryCompound>("MEDIUM");
  const [gridPosition, setGridPosition] = useState(5);
  const [rainfallMode, setRainfallMode] = useState<RainfallMode>("dry");
  const [gapAhead, setGapAhead] = useState(1.1);
  const [regEra, setRegEra] = useState<RegEra>("2022-2025");
  const [enableScWhatIf, setEnableScWhatIf] = useState(true);
  const [scLap, setScLap] = useState(24);

  const [strategyRes, setStrategyRes] = useState<StrategyComparisonResponse | null>(null);
  const [whatIfRes, setWhatIfRes] = useState<WhatIfResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .metrics()
      .then((res) => setCircuits(res.circuits))
      .catch(() => {});
  }, []);

  const currentCircuit = useMemo(
    () => circuits.find((c) => c.key === circuit),
    [circuits, circuit]
  );
  const maxLaps = currentCircuit?.total_laps || 62;

  const runSimulation = async () => {
    setLoading(true);
    setError(null);
    try {
      const clampedSc = Math.min(Math.max(4, scLap), maxLaps - 4);
      if (enableScWhatIf) {
        const wi = await api.simulateWhatIf({
          circuit,
          sc_lap: clampedSc,
          start_compound: startCompound,
          grid_position: gridPosition,
          rainfall_mode: rainfallMode,
          gap_ahead_init: gapAhead,
          reg_era: regEra,
        });
        setWhatIfRes(wi);
        setStrategyRes(wi.sc_scenario);
      } else {
        const res = await api.simulateStrategy({
          circuit,
          start_compound: startCompound,
          grid_position: gridPosition,
          rainfall_mode: rainfallMode,
          sc_lap: null,
          gap_ahead_init: gapAhead,
          reg_era: regEra,
        });
        setWhatIfRes(null);
        setStrategyRes(res);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : "Simulation failed");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void runSimulation();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [circuit, startCompound, rainfallMode, regEra, enableScWhatIf, scLap]);

  const lapChartData = useMemo(() => {
    if (!strategyRes) return [];
    const rl = strategyRes.strategies.find((s) => s.strategy_name.includes("PPO"));
    const dp = strategyRes.strategies.find((s) => s.strategy_name.includes("DP"));
    const f1 = strategyRes.strategies.find((s) => s.strategy_name.includes("1-Stop"));
    const f2 = strategyRes.strategies.find((s) => s.strategy_name.includes("2-Stop"));
    const len = rl?.lap_history.length || 0;
    const rows = [];
    for (let i = 0; i < len; i++) {
      rows.push({
        lap: rl!.lap_history[i].lap,
        rl: rl!.lap_history[i].lap_time_sec,
        dp: dp?.lap_history[i]?.lap_time_sec ?? 0,
        f1: f1?.lap_history[i]?.lap_time_sec ?? 0,
        f2: f2?.lap_history[i]?.lap_time_sec ?? 0,
      });
    }
    return rows;
  }, [strategyRes]);

  const rlPitMarkers = useMemo(() => {
    const rl = strategyRes?.strategies.find((s) => s.strategy_name.includes("PPO"));
    return rl?.pit_laps || [];
  }, [strategyRes]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-extrabold text-white">Interactive Strategy Lab</h1>
          <p className="mt-1 text-sm text-gray-400">
            Pit-wall simulation comparing MaskablePPO (RL), DP Optimal, Fixed 1-Stop, and Fixed
            2-Stop with live What-If Safety Car &amp; weather crossover controls.
          </p>
        </div>
        <button onClick={() => void runSimulation()} disabled={loading} className="pit-btn-primary">
          <Play className="h-4 w-4" />
          {loading ? "Simulating..." : "Re-Run Rollout"}
        </button>
      </div>

      {/* Controls */}
      <section className="pit-card grid grid-cols-1 gap-4 p-5 md:grid-cols-2 lg:grid-cols-4">
        <div>
          <label className="mb-1.5 flex items-center gap-1.5 font-mono text-[11px] uppercase text-gray-400">
            <Sliders className="h-3.5 w-3.5 text-f1-red" /> Circuit
          </label>
          <select
            value={circuit}
            onChange={(e) => setCircuit(e.target.value)}
            className="pit-input w-full"
          >
            {(circuits.length
              ? circuits
              : [
                  { key: "bahrain", name: "Bahrain Grand Prix" },
                  { key: "singapore", name: "Singapore Grand Prix" },
                  { key: "monaco", name: "Monaco Grand Prix" },
                  { key: "silverstone", name: "British Grand Prix" },
                ]
            ).map((c) => (
              <option key={c.key} value={c.key}>
                {c.name}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="mb-1.5 block font-mono text-[11px] uppercase text-gray-400">
            Start Compound &amp; Reg Era
          </label>
          <div className="flex gap-2">
            <select
              value={startCompound}
              onChange={(e) => setStartCompound(e.target.value as DryCompound)}
              className="pit-input w-1/2"
            >
              <option value="SOFT">SOFT</option>
              <option value="MEDIUM">MEDIUM</option>
              <option value="HARD">HARD</option>
            </select>
            <select
              value={regEra}
              onChange={(e) => setRegEra(e.target.value as RegEra)}
              className="pit-input w-1/2"
            >
              <option value="2022-2025">2022-2025</option>
              <option value="2026">2026 Active</option>
            </select>
          </div>
        </div>

        <div>
          <label className="mb-1.5 flex items-center gap-1.5 font-mono text-[11px] uppercase text-gray-400">
            <CloudRain className="h-3.5 w-3.5 text-sky-400" /> Weather Regime
          </label>
          <div className="grid grid-cols-3 gap-1.5 rounded-lg border border-pit-border bg-obsidian p-1">
            {(["dry", "mixed", "wet"] as RainfallMode[]).map((mode) => (
              <button
                key={mode}
                type="button"
                onClick={() => setRainfallMode(mode)}
                className={`rounded-md py-1.5 font-mono text-xs font-semibold uppercase transition ${
                  rainfallMode === mode
                    ? "bg-f1-red text-white"
                    : "text-gray-400 hover:text-white"
                }`}
              >
                {mode}
              </button>
            ))}
          </div>
        </div>

        <div>
          <label className="mb-1.5 flex items-center justify-between font-mono text-[11px] uppercase text-gray-400">
            <span className="flex items-center gap-1.5">
              <Wind className="h-3.5 w-3.5 text-amber-400" /> Traffic Gap Ahead
            </span>
            <span className="text-white">{gapAhead.toFixed(1)}s</span>
          </label>
          <input
            type="range"
            min={0.4}
            max={4.5}
            step={0.1}
            value={gapAhead}
            onChange={(e) => setGapAhead(parseFloat(e.target.value))}
            onMouseUp={() => void runSimulation()}
            className="w-full accent-f1-red"
          />
          <div className="mt-1 flex justify-between font-mono text-[10px] text-gray-500">
            <span>0.4s (Dirty Air)</span>
            <span>Grid P{gridPosition}</span>
            <span>4.5s (Clean Air)</span>
          </div>
        </div>

        {/* What-If Safety Car Banner Control */}
        <div className="col-span-full flex flex-col justify-between gap-4 rounded-xl border border-amber-500/30 bg-amber-500/5 p-4 sm:flex-row sm:items-center">
          <div className="flex items-center gap-3">
            <input
              id="sc-toggle"
              type="checkbox"
              checked={enableScWhatIf}
              onChange={(e) => setEnableScWhatIf(e.target.checked)}
              className="h-4 w-4 accent-amber-500"
            />
            <label htmlFor="sc-toggle" className="cursor-pointer">
              <div className="flex items-center gap-2 text-sm font-bold text-amber-300">
                <ShieldAlert className="h-4 w-4" />
                What-If Safety Car Deployment
              </div>
              <p className="text-xs text-gray-400">
                Inject a Safety Car on Lap X to test discounted pit-loss timing &amp; RL reactivity.
              </p>
            </label>
          </div>

          <div className="flex min-w-[260px] flex-col gap-1">
            <div className="flex justify-between font-mono text-xs">
              <span className="text-gray-400">SC Deployment Lap</span>
              <span className="font-bold text-amber-300">
                {enableScWhatIf ? `LAP ${Math.min(scLap, maxLaps - 4)} / ${maxLaps}` : "OFF"}
              </span>
            </div>
            <input
              type="range"
              min={5}
              max={Math.max(10, maxLaps - 5)}
              value={Math.min(scLap, maxLaps - 5)}
              disabled={!enableScWhatIf}
              onChange={(e) => setScLap(parseInt(e.target.value, 10))}
              className="w-full accent-amber-400 disabled:opacity-40"
            />
          </div>

          <div className="flex items-center gap-2">
            <label className="font-mono text-[11px] uppercase text-gray-400">Grid</label>
            <input
              type="number"
              min={1}
              max={20}
              value={gridPosition}
              onChange={(e) => setGridPosition(Math.min(20, Math.max(1, Number(e.target.value))))}
              className="pit-input w-20 text-center font-mono"
            />
          </div>
        </div>
      </section>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      {whatIfRes && (
        <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <KpiCard
            label="Pit Wall SC Call"
            value={whatIfRes.recommended_call === "BOX_UNDER_SC" ? "BOX NOW" : "STAY OUT"}
            subtext={`SC on Lap ${whatIfRes.sc_lap} · Target ${whatIfRes.box_under_sc_compound}`}
            accent={whatIfRes.recommended_call === "BOX_UNDER_SC" ? "emerald" : "amber"}
            icon={<AlertTriangle className="h-4 w-4" />}
          />
          <KpiCard
            label="SC Pit Advantage"
            value={`${whatIfRes.estimated_sc_pit_advantage_sec >= 0 ? "+" : ""}${whatIfRes.estimated_sc_pit_advantage_sec.toFixed(2)}s`}
            subtext={`SC pit loss ${whatIfRes.sc_pit_loss_sec}s vs Green ${whatIfRes.green_pit_loss_sec}s`}
            accent="red"
          />
          <KpiCard
            label="RL vs Fixed 1-Stop"
            value={`${whatIfRes.sc_scenario.rl_vs_fixed_1stop_gain_sec >= 0 ? "+" : ""}${whatIfRes.sc_scenario.rl_vs_fixed_1stop_gain_sec.toFixed(2)}s`}
            subtext="Net race time saved by MaskablePPO"
            accent="emerald"
          />
          <KpiCard
            label="RL Gap to DP Optimal"
            value={`${whatIfRes.sc_scenario.rl_gap_to_dp_sec >= 0 ? "+" : ""}${whatIfRes.sc_scenario.rl_gap_to_dp_sec.toFixed(2)}s`}
            subtext="Zero-lookahead RL vs oracle DP"
            accent="blue"
          />
        </section>
      )}

      {strategyRes && (
        <>
          <StintTimeline
            strategies={strategyRes.strategies}
            totalLaps={strategyRes.total_laps}
            scLap={enableScWhatIf ? Math.min(scLap, maxLaps - 4) : null}
          />

          <DegradationChart
            title="Lap-by-Lap Pace Evolution (RL vs DP Optimal vs Baselines)"
            subtitle={`Includes pit-loss spikes, fuel burn-off, tyre cliff degradation, and ${
              enableScWhatIf ? `Safety Car neutralization on Lap ${Math.min(scLap, maxLaps - 4)}` : "green-flag running"
            }`}
            data={lapChartData}
            xKey="lap"
            xLabel="Race Lap"
            yLabel="Lap Time (s)"
            pitMarkers={rlPitMarkers}
            scLap={enableScWhatIf ? Math.min(scLap, maxLaps - 4) : null}
            series={[
              { key: "rl", label: "MaskablePPO (RL)", color: "#E10600" },
              { key: "dp", label: "DP Optimal", color: "#22C55E" },
              { key: "f1", label: "Fixed 1-Stop", color: "#F59E0B", dashed: true },
              { key: "f2", label: "Fixed 2-Stop", color: "#38BDF8", dashed: true },
            ]}
          />

          <div className="pit-card overflow-x-auto p-5">
            <h3 className="mb-3 text-sm font-bold uppercase tracking-wider text-white">
              Strategy Comparison Matrix
            </h3>
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-pit-border font-mono uppercase text-gray-400">
                  <th className="py-2 pr-4">Strategy</th>
                  <th className="py-2 pr-4">Compounds</th>
                  <th className="py-2 pr-4">Pit Laps</th>
                  <th className="py-2 pr-4">Total Time</th>
                  <th className="py-2 pr-4">vs Best Fixed</th>
                  <th className="py-2 pr-4">FIA 2-Comp</th>
                  <th className="py-2">Proj. Finish</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-pit-border/60 font-mono">
                {strategyRes.strategies.map((s) => (
                  <tr key={s.strategy_name} className="hover:bg-carbon-light/60">
                    <td className="py-2.5 pr-4 font-sans font-semibold text-white">
                      {s.strategy_name}
                    </td>
                    <td className="py-2.5 pr-4">
                      <div className="flex flex-wrap gap-1">
                        {s.stints.map((st, idx) => (
                          <TyreBadge key={`${st.compound}-${idx}`} compound={st.compound} compact />
                        ))}
                      </div>
                    </td>
                    <td className="py-2.5 pr-4 text-gray-300">
                      {s.pit_laps.length ? s.pit_laps.map((l) => `L${l}`).join(", ") : "None"}
                    </td>
                    <td className="py-2.5 pr-4 text-white">{s.total_time_sec.toFixed(2)}s</td>
                    <td
                      className={`py-2.5 pr-4 font-bold ${
                        s.delta_vs_best_fixed_sec <= 0 ? "text-emerald-400" : "text-amber-300"
                      }`}
                    >
                      {s.delta_vs_best_fixed_sec >= 0 ? "+" : ""}
                      {s.delta_vs_best_fixed_sec.toFixed(2)}s
                    </td>
                    <td className="py-2.5 pr-4">
                      <span
                        className={`rounded px-2 py-0.5 text-[10px] font-bold uppercase ${
                          s.two_compound_valid
                            ? "bg-emerald-500/20 text-emerald-400"
                            : "bg-rose-500/20 text-rose-400"
                        }`}
                      >
                        {s.two_compound_valid ? "VALID" : "PENALTY"}
                      </span>
                    </td>
                    <td className="py-2.5 font-bold text-white">P{s.expected_finish_position}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
