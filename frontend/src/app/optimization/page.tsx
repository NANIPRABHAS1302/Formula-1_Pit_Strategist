"use client";

import { useEffect, useMemo, useState } from "react";
import { Award, Cpu, Play, RefreshCw, Target } from "lucide-react";
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { api } from "@/lib/api";
import type { OptimizationBenchmarkResponse } from "@/lib/types";
import { KpiCard } from "@/components/KpiCard";

const ALG_COLORS: Record<string, string> = {
  DE: "#22C55E",
  "CMA-ES": "#38BDF8",
  GA: "#E10600",
  PSO: "#F59E0B",
  ABC: "#A855F7",
  Random: "#9CA3AF",
};

export default function OptimizationBenchmarkPage() {
  const [circuit, setCircuit] = useState("bahrain");
  const [era, setEra] = useState<"2018-2025" | "2026">("2026");
  const [budget, setBudget] = useState(120);
  const [nSeeds, setNSeeds] = useState(5);

  const [bench, setBench] = useState<OptimizationBenchmarkResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadSavedBenchmark = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.optimizationBenchmark();
      setBench(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load saved benchmark");
    } finally {
      setLoading(false);
    }
  };

  const runCustomBenchmark = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.optimizationRun({ circuit, era, budget, n_seeds: nSeeds });
      setBench(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to execute optimization run");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadSavedBenchmark();
  }, []);

  const convergenceData = useMemo(() => {
    if (!bench) return [];
    const algs = Object.keys(bench.convergence_curves);
    const len = bench.convergence_curves[algs[0]]?.length || 0;
    const winner = bench.winner_algorithm;
    const rows = [];
    for (let i = 0; i < len; i++) {
      const evalPt = bench.convergence_curves[algs[0]][i].eval;
      const row: Record<string, number | [number, number]> = { eval: evalPt };
      for (const alg of algs) {
        const pt = bench.convergence_curves[alg][i];
        row[alg] = pt.median;
        if (alg === winner) {
          row.winner_iqr = [pt.q25, pt.q75];
        }
      }
      rows.push(row);
    }
    return rows;
  }, [bench]);

  const winnerRow = bench?.summary_table.find((r) => r.is_winner) ?? bench?.summary_table[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-extrabold text-white">
            Soft Computing Optimization Benchmark
          </h1>
          <p className="mt-1 text-sm text-gray-400">
            Fair equal-budget comparison of GA, PSO, ABC, DE, CMA-ES &amp; Random Search with Deb
            feasibility rules, shared CRN Safety Car scenarios, exact DP reference, and Wilcoxon +
            Holm statistics.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            onClick={() => void loadSavedBenchmark()}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-lg border border-pit-border bg-carbon px-3.5 py-2 text-xs font-semibold text-gray-200 hover:bg-carbon-light"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            Load 30-Seed Report
          </button>
          <button
            onClick={() => void runCustomBenchmark()}
            disabled={loading}
            className="pit-btn-primary"
          >
            <Play className="h-4 w-4" />
            {loading ? "Optimizing..." : "Run Live Benchmark"}
          </button>
        </div>
      </div>

      {/* Custom Run Controls */}
      <section className="pit-card grid grid-cols-1 gap-4 p-5 md:grid-cols-4">
        <div>
          <label className="mb-1.5 block font-mono text-[11px] uppercase text-gray-400">
            Circuit
          </label>
          <select value={circuit} onChange={(e) => setCircuit(e.target.value)} className="pit-input w-full">
            <option value="bahrain">Bahrain</option>
            <option value="monza">Monza</option>
            <option value="monaco">Monaco</option>
            <option value="silverstone">Silverstone</option>
            <option value="singapore">Singapore</option>
            <option value="spa">Spa-Francorchamps</option>
          </select>
        </div>

        <div>
          <label className="mb-1.5 block font-mono text-[11px] uppercase text-gray-400">
            Era
          </label>
          <select
            value={era}
            onChange={(e) => setEra(e.target.value as "2018-2025" | "2026")}
            className="pit-input w-full"
          >
            <option value="2026">2026 Active Aero</option>
            <option value="2018-2025">2018–2025 DRS</option>
          </select>
        </div>

        <div>
          <label className="mb-1.5 flex justify-between font-mono text-[11px] uppercase text-gray-400">
            <span>Eval Budget</span>
            <span className="text-white">{budget} evals</span>
          </label>
          <input
            type="range"
            min={60}
            max={240}
            step={20}
            value={budget}
            onChange={(e) => setBudget(parseInt(e.target.value, 10))}
            className="w-full accent-f1-red"
          />
        </div>

        <div>
          <label className="mb-1.5 flex justify-between font-mono text-[11px] uppercase text-gray-400">
            <span>Live Seeds</span>
            <span className="text-white">{nSeeds} seeds</span>
          </label>
          <input
            type="range"
            min={3}
            max={15}
            step={1}
            value={nSeeds}
            onChange={(e) => setNSeeds(parseInt(e.target.value, 10))}
            className="w-full accent-amber-400"
          />
        </div>
      </section>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      {bench && (
        <>
          <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <KpiCard
              label="Top Metaheuristic"
              value={bench.winner_algorithm}
              subtext={`Median F(x) = ${winnerRow?.median_objective.toFixed(2)}s (${bench.n_seeds} seeds)`}
              accent="emerald"
              icon={<Award className="h-4 w-4" />}
            />
            <KpiCard
              label="DP Ground-Truth Reference"
              value={`${bench.dp_reference.objective.toFixed(2)}s`}
              subtext={`E[T]=${bench.dp_reference.expected_race_time.toFixed(1)}s · CVaR₉₀=${bench.dp_reference.cvar_90.toFixed(1)}s`}
              accent="blue"
              icon={<Target className="h-4 w-4" />}
            />
            <KpiCard
              label="Winner Median DP Gap"
              value={`+${winnerRow?.median_dp_gap_sec.toFixed(2)}s`}
              subtext={`IQR ${winnerRow?.iqr_dp_gap_sec.toFixed(2)}s · ${winnerRow?.median_dp_gap_pct.toFixed(3)}%`}
              accent="amber"
              icon={<Cpu className="h-4 w-4" />}
            />
            <KpiCard
              label="Winner Feasibility Rate"
              value={`${((winnerRow?.feasibility_rate || 0) * 100).toFixed(0)}%`}
              subtext={`Budget=${bench.budget} evals · ${bench.crn_scenarios} CRN scenarios`}
              accent="red"
            />
          </section>

          {/* Anytime Convergence Curves (Median + IQR Band + DP Optimum Line) */}
          <section className="pit-card p-5">
            <h3 className="text-sm font-bold uppercase tracking-wider text-white">
              Anytime Convergence Curves (Median ± Winner IQR vs. DP Optimum)
            </h3>
            <p className="mt-0.5 text-xs text-gray-400">
              {bench.circuit_name} ({bench.era}) · {bench.n_seeds} seeds · Shared CRN Safety Car scenarios
            </p>
            <div className="mt-4 h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={convergenceData} margin={{ top: 10, right: 16, left: 10, bottom: 14 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#22283A" />
                  <XAxis dataKey="eval" stroke="#9CA3AF" tick={{ fill: "#9CA3AF", fontSize: 11 }} label={{ value: "Function Evaluations", position: "insideBottom", offset: -8, fill: "#9CA3AF", fontSize: 11 }} />
                  <YAxis stroke="#9CA3AF" tick={{ fill: "#9CA3AF", fontSize: 11 }} domain={["auto", "auto"]} unit="s" />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#11141D", borderColor: "#262C3D", borderRadius: 10, fontSize: 12 }}
                  />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <ReferenceLine
                    y={bench.dp_reference.objective}
                    stroke="#FFFFFF"
                    strokeDasharray="6 4"
                    strokeWidth={1.8}
                    label={{ value: `DP Opt (${bench.dp_reference.objective.toFixed(1)}s)`, fill: "#E5E7EB", fontSize: 10, position: "insideTopRight" }}
                  />
                  <Area
                    type="monotone"
                    dataKey="winner_iqr"
                    name={`${bench.winner_algorithm} IQR (Q25–Q75)`}
                    fill={ALG_COLORS[bench.winner_algorithm] || "#22C55E"}
                    fillOpacity={0.14}
                    stroke="none"
                  />
                  {Object.keys(bench.convergence_curves).map((alg) => (
                    <Line
                      key={alg}
                      type="monotone"
                      dataKey={alg}
                      name={alg}
                      stroke={ALG_COLORS[alg] || "#94A3B8"}
                      strokeWidth={alg === bench.winner_algorithm ? 2.6 : 1.7}
                      dot={false}
                    />
                  ))}
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          </section>

          {/* ECDF + Pareto Front */}
          <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
            <div className="pit-card p-5">
              <h3 className="text-sm font-bold uppercase tracking-wider text-white">
                ECDF Performance Profile
              </h3>
              <p className="mt-0.5 text-xs text-gray-400">
                Fraction of {bench.n_seeds} seeds solving within τ seconds of the DP optimum
              </p>
              <div className="mt-4 h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={bench.ecdf_profile}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#22283A" />
                    <XAxis dataKey="tau_sec" stroke="#9CA3AF" tick={{ fill: "#9CA3AF", fontSize: 11 }} unit="s" />
                    <YAxis stroke="#9CA3AF" domain={[0, 1]} tick={{ fill: "#9CA3AF", fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#11141D", borderColor: "#262C3D", borderRadius: 10, fontSize: 12 }}
                    />
                    <Legend wrapperStyle={{ fontSize: 11 }} />
                    {Object.keys(bench.convergence_curves).map((alg) => (
                      <Line
                        key={alg}
                        type="stepAfter"
                        dataKey={alg}
                        stroke={ALG_COLORS[alg] || "#94A3B8"}
                        strokeWidth={2}
                        dot={false}
                      />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="pit-card p-5">
              <h3 className="text-sm font-bold uppercase tracking-wider text-white">
                ε-Constraint Pareto Front (Race Time vs. Thermal Margin)
              </h3>
              <p className="mt-0.5 text-xs text-gray-400">
                Opening cooling louvres increases PU thermal margin (°C) at the expense of lap drag
              </p>
              <div className="mt-4 h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 10, right: 16, left: 6, bottom: 12 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#22283A" />
                    <XAxis
                      type="number"
                      dataKey="thermal_margin_c"
                      name="Thermal Margin"
                      unit="°C"
                      stroke="#9CA3AF"
                      tick={{ fill: "#9CA3AF", fontSize: 11 }}
                    />
                    <YAxis
                      type="number"
                      dataKey="expected_race_time_sec"
                      name="Race Time"
                      unit="s"
                      domain={["auto", "auto"]}
                      stroke="#9CA3AF"
                      tick={{ fill: "#9CA3AF", fontSize: 11 }}
                    />
                    <ZAxis range={[60, 120]} />
                    <Tooltip
                      cursor={{ strokeDasharray: "3 3" }}
                      contentStyle={{ backgroundColor: "#11141D", borderColor: "#262C3D", borderRadius: 10, fontSize: 12 }}
                    />
                    <Scatter
                      name="Pareto Optimal"
                      data={bench.pareto_front}
                      fill="#E10600"
                      line={{ stroke: "#F59E0B", strokeWidth: 2 }}
                    />
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>
          </section>

          {/* Wilcoxon + Holm Statistics Table */}
          <section className="pit-card overflow-x-auto p-5">
            <h3 className="mb-3 text-sm font-bold uppercase tracking-wider text-white">
              Statistical Benchmark Table (Median, IQR, DP Gap, Wilcoxon + Holm-Bonferroni)
            </h3>
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-pit-border font-mono uppercase text-gray-400">
                  <th className="py-2 pr-3">Algorithm</th>
                  <th className="py-2 pr-3">Feasible %</th>
                  <th className="py-2 pr-3">Median F(x)</th>
                  <th className="py-2 pr-3">IQR</th>
                  <th className="py-2 pr-3">DP Gap (s)</th>
                  <th className="py-2 pr-3">Thermal Margin</th>
                  <th className="py-2 pr-3">Wilcoxon p (raw)</th>
                  <th className="py-2">Holm p-adj</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-pit-border/50 font-mono">
                {bench.summary_table.map((row) => (
                  <tr key={row.algorithm} className="hover:bg-carbon-light/60">
                    <td className="py-2.5 pr-3 font-sans font-bold text-white">
                      <span className="inline-flex items-center gap-2">
                        <span
                          className="h-2.5 w-2.5 rounded-full"
                          style={{ backgroundColor: ALG_COLORS[row.algorithm] || "#94A3B8" }}
                        />
                        {row.algorithm}
                        {row.is_winner && (
                          <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 font-mono text-[10px] text-emerald-400">
                            WINNER
                          </span>
                        )}
                      </span>
                    </td>
                    <td className="py-2.5 pr-3 text-gray-200">{(row.feasibility_rate * 100).toFixed(0)}%</td>
                    <td className="py-2.5 pr-3 text-white">{row.median_objective.toFixed(2)}s</td>
                    <td className="py-2.5 pr-3 text-gray-300">{row.iqr_objective.toFixed(2)}s</td>
                    <td className="py-2.5 pr-3 text-amber-300">+{row.median_dp_gap_sec.toFixed(2)}s</td>
                    <td className="py-2.5 pr-3 text-sky-300">+{row.best_thermal_margin_c.toFixed(1)}°C</td>
                    <td className="py-2.5 pr-3 text-gray-400">
                      {row.is_winner ? "—" : row.wilcoxon_p_raw.toExponential(2)}
                    </td>
                    <td className="py-2.5">
                      {row.is_winner ? (
                        <span className="text-emerald-400">REF</span>
                      ) : (
                        <span
                          className={
                            row.vs_winner_significant ? "font-bold text-rose-400" : "text-gray-300"
                          }
                        >
                          {row.wilcoxon_p_holm < 0.001
                            ? row.wilcoxon_p_holm.toExponential(2)
                            : row.wilcoxon_p_holm.toFixed(4)}
                          {row.vs_winner_significant ? " *" : ""}
                        </span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>
        </>
      )}
    </div>
  );
}
