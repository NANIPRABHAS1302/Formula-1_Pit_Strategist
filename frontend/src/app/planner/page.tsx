"use client";

import { useEffect, useState } from "react";
import { Compass, Flag, Play, Sparkles, Thermometer } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "@/lib/api";
import type { CircuitSpec, NextRacePlannerResponse, RegEra } from "@/lib/types";
import { KpiCard } from "@/components/KpiCard";
import { getCompoundColor, TyreBadge } from "@/components/TyreBadge";

export default function NextRacePlannerPage() {
  const [circuits, setCircuits] = useState<CircuitSpec[]>([]);
  const [circuit, setCircuit] = useState("silverstone");
  const [gridPosition, setGridPosition] = useState(6);
  const [trackTemp, setTrackTemp] = useState(29);
  const [regEra, setRegEra] = useState<RegEra>("2022-2025");

  const [plannerRes, setPlannerRes] = useState<NextRacePlannerResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .metrics()
      .then((res) => setCircuits(res.circuits))
      .catch(() => {});
  }, []);

  const runPlanner = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.simulateNextRace({
        circuit,
        grid_position: gridPosition,
        track_temp: trackTemp,
        reg_era: regEra,
        n_seeds: 100,
      });
      setPlannerRes(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Planner simulation failed");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void runPlanner();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [circuit, regEra]);

  const topStrat = plannerRes?.top_strategies[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-extrabold text-white">Next Race Pre-Race Strategy Planner</h1>
          <p className="mt-1 text-sm text-gray-400">
            100-seed Monte Carlo evaluation under stochastic Safety Cars, thermal drift, and rain
            showers — ranking the top 3 race strategies and projected finishing distribution.
          </p>
        </div>
        <button onClick={() => void runPlanner()} disabled={loading} className="pit-btn-primary">
          <Play className="h-4 w-4" />
          {loading ? "Running 100 Seeds..." : "Run 100-Seed Monte Carlo"}
        </button>
      </div>

      <section className="pit-card grid grid-cols-1 gap-4 p-5 md:grid-cols-4">
        <div>
          <label className="mb-1.5 flex items-center gap-1.5 font-mono text-[11px] uppercase text-gray-400">
            <Compass className="h-3.5 w-3.5 text-f1-red" /> Grand Prix Circuit
          </label>
          <select
            value={circuit}
            onChange={(e) => {
              const key = e.target.value;
              setCircuit(key);
              const found = circuits.find((c) => c.key === key);
              if (found) setTrackTemp(Math.round(found.default_track_temp));
            }}
            className="pit-input w-full"
          >
            {(circuits.length
              ? circuits
              : [
                  { key: "silverstone", name: "British Grand Prix" },
                  { key: "bahrain", name: "Bahrain Grand Prix" },
                  { key: "monza", name: "Italian Grand Prix" },
                  { key: "interlagos", name: "Sao Paulo Grand Prix" },
                ]
            ).map((c) => (
              <option key={c.key} value={c.key}>
                {c.name}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="mb-1.5 flex items-center justify-between font-mono text-[11px] uppercase text-gray-400">
            <span className="flex items-center gap-1">
              <Flag className="h-3.5 w-3.5 text-emerald-400" /> Starting Grid
            </span>
            <span className="text-white">P{gridPosition}</span>
          </label>
          <input
            type="range"
            min={1}
            max={20}
            value={gridPosition}
            onChange={(e) => setGridPosition(parseInt(e.target.value, 10))}
            className="w-full accent-f1-red"
          />
        </div>

        <div>
          <label className="mb-1.5 flex items-center justify-between font-mono text-[11px] uppercase text-gray-400">
            <span className="flex items-center gap-1">
              <Thermometer className="h-3.5 w-3.5 text-amber-400" /> Track Temp
            </span>
            <span className="text-white">{trackTemp}°C</span>
          </label>
          <input
            type="range"
            min={15}
            max={50}
            value={trackTemp}
            onChange={(e) => setTrackTemp(parseInt(e.target.value, 10))}
            className="w-full accent-amber-400"
          />
        </div>

        <div>
          <label className="mb-1.5 block font-mono text-[11px] uppercase text-gray-400">
            Regulation Era
          </label>
          <div className="grid grid-cols-2 gap-1.5 rounded-lg border border-pit-border bg-obsidian p-1">
            {(["2022-2025", "2026"] as RegEra[]).map((era) => (
              <button
                key={era}
                type="button"
                onClick={() => setRegEra(era)}
                className={`rounded-md py-1.5 font-mono text-xs font-semibold transition ${
                  regEra === era ? "bg-f1-red text-white" : "text-gray-400 hover:text-white"
                }`}
              >
                {era === "2026" ? "2026 Active" : "2025 Ground"}
              </button>
            ))}
          </div>
        </div>
      </section>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      {plannerRes && (
        <>
          <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <KpiCard
              label="Expected Finish"
              value={`P${plannerRes.expected_finish_position.toFixed(1)}`}
              subtext={`From Grid P${plannerRes.grid_position} over ${plannerRes.n_seeds} MC seeds`}
              accent="red"
              icon={<Sparkles className="h-4 w-4" />}
            />
            <KpiCard
              label="Podium Probability"
              value={`${(plannerRes.podium_probability * 100).toFixed(1)}%`}
              subtext={`Points Finish Prob: ${(plannerRes.points_probability * 100).toFixed(1)}%`}
              accent="emerald"
            />
            <KpiCard
              label="Circuit SC Hazard"
              value={`${(plannerRes.sc_probability_circuit * 100).toFixed(0)}%`}
              subtext={`${plannerRes.is_street ? "Street circuit" : "Permanent track"} · ${plannerRes.total_laps} laps`}
              accent="amber"
            />
            <KpiCard
              label="Optimal Mean Time"
              value={topStrat ? `${topStrat.mean_race_time_sec.toFixed(1)}s` : "—"}
              subtext={
                topStrat
                  ? `P10–P90: ${topStrat.p10_race_time_sec.toFixed(1)}s – ${topStrat.p90_race_time_sec.toFixed(1)}s`
                  : ""
              }
              accent="blue"
            />
          </section>

          <section className="grid grid-cols-1 gap-5 lg:grid-cols-3">
            {plannerRes.top_strategies.map((strat, idx) => (
              <div
                key={strat.strategy_name}
                className={`pit-card flex flex-col justify-between p-5 ${
                  idx === 0 ? "border-f1-red/70 ring-1 ring-f1-red/30" : ""
                }`}
              >
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="rounded bg-carbon-light px-2 py-0.5 font-mono text-[11px] font-bold uppercase text-gray-300">
                      Rank #{idx + 1}
                    </span>
                    <TyreBadge compound={strat.start_compound} />
                  </div>
                  <h3 className="mt-3 text-base font-bold text-white">{strat.strategy_name}</h3>

                  <div className="mt-4 grid grid-cols-2 gap-3 font-mono text-xs">
                    <div className="rounded-lg bg-obsidian p-2.5">
                      <div className="text-[10px] uppercase text-gray-400">Mean Time</div>
                      <div className="mt-0.5 text-sm font-bold text-white">
                        {strat.mean_race_time_sec.toFixed(2)}s
                      </div>
                    </div>
                    <div className="rounded-lg bg-obsidian p-2.5">
                      <div className="text-[10px] uppercase text-gray-400">Exp. Finish</div>
                      <div className="mt-0.5 text-sm font-bold text-emerald-400">
                        P{strat.expected_finish_position.toFixed(1)}
                      </div>
                    </div>
                    <div className="rounded-lg bg-obsidian p-2.5">
                      <div className="text-[10px] uppercase text-gray-400">Podium %</div>
                      <div className="mt-0.5 text-sm font-bold text-amber-300">
                        {(strat.podium_probability * 100).toFixed(1)}%
                      </div>
                    </div>
                    <div className="rounded-lg bg-obsidian p-2.5">
                      <div className="text-[10px] uppercase text-gray-400">Avg Stops</div>
                      <div className="mt-0.5 text-sm font-bold text-sky-300">
                        {strat.avg_stops.toFixed(2)}
                      </div>
                    </div>
                  </div>
                </div>

                <div className="mt-4">
                  <div className="mb-1.5 font-mono text-[10px] uppercase text-gray-400">
                    Representative Stint Split
                  </div>
                  <div className="flex h-6 overflow-hidden rounded-md border border-pit-border">
                    {strat.stints_preview.map((st, sIdx) => {
                      const len = Math.max(1, st.end_lap - st.start_lap + 1);
                      const pct = (len / plannerRes.total_laps) * 100;
                      const bg = getCompoundColor(st.compound);
                      const dark = st.compound === "MEDIUM" || st.compound === "HARD";
                      return (
                        <div
                          key={`${st.compound}-${sIdx}`}
                          style={{ width: `${pct}%`, backgroundColor: bg }}
                          className={`flex items-center justify-center font-mono text-[10px] font-black ${
                            dark ? "text-obsidian" : "text-white"
                          }`}
                        >
                          {st.compound[0]}
                          {len}
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>
            ))}
          </section>

          {topStrat && (
            <section className="pit-card p-5">
              <h3 className="text-sm font-bold uppercase tracking-wider text-white">
                Driver Finishing Position Probability Distribution ({topStrat.strategy_name})
              </h3>
              <p className="mt-0.5 text-xs text-gray-400">
                100-seed Monte Carlo finish outcomes for {plannerRes.circuit_name} ({plannerRes.reg_era} regs)
              </p>
              <div className="mt-4 h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={topStrat.finish_distribution.map((d) => ({
                      pos: `P${d.position}`,
                      probPct: Number((d.probability * 100).toFixed(1)),
                    }))}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="#22283A" />
                    <XAxis dataKey="pos" stroke="#9CA3AF" tick={{ fill: "#E5E7EB", fontSize: 12 }} />
                    <YAxis
                      stroke="#9CA3AF"
                      tick={{ fill: "#9CA3AF", fontSize: 11 }}
                      unit="%"
                    />
                    <Tooltip
                      formatter={(v: number) => [`${v}%`, "Probability"]}
                      contentStyle={{
                        backgroundColor: "#11141D",
                        borderColor: "#262C3D",
                        borderRadius: 10,
                      }}
                    />
                    <Bar dataKey="probPct" fill="#E10600" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}
