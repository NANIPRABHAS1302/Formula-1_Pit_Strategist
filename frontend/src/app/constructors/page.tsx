"use client";

import { useEffect, useMemo, useState } from "react";
import { Factory, Play, Trophy, Wrench } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "@/lib/api";
import type {
  ConstructorsProjectionResponse,
  ConstructorStanding,
  DevelopmentTrajectoryResponse,
  RegEra,
} from "@/lib/types";
import { KpiCard } from "@/components/KpiCard";

export default function ConstructorsPage() {
  const [regEra, setRegEra] = useState<RegEra>("2026");
  const [remainingRaces, setRemainingRaces] = useState(10);
  const [upgradeIntensity, setUpgradeIntensity] = useState(1.0);

  const [standings, setStandings] = useState<ConstructorStanding[]>([]);
  const [projection, setProjection] = useState<ConstructorsProjectionResponse | null>(null);
  const [development, setDevelopment] = useState<DevelopmentTrajectoryResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const loadData = async () => {
    setLoading(true);
    setError(null);
    try {
      const season = regEra === "2026" ? 2026 : 2025;
      const [stRes, projRes, devRes] = await Promise.all([
        api.constructorsStandings(season),
        api.constructorsProjection({
          n_sims: 600,
          remaining_races: remainingRaces,
          reg_era: regEra,
          upgrade_intensity: upgradeIntensity,
        }),
        api.constructorsDevelopment(regEra),
      ]);
      setStandings(stRes.standings);
      setProjection(projRes);
      setDevelopment(devRes);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load constructors simulation");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void loadData();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [regEra, remainingRaces]);

  const devChartData = useMemo(() => {
    if (!development) return [];
    const topTeams = development.teams.slice(0, 6);
    return development.rounds.map((rnd, idx) => {
      const row: Record<string, number | string> = { round: `R${rnd}` };
      for (const t of topTeams) {
        row[t.constructor] = t.series[idx]?.pace_offset_sec ?? 0;
      }
      return row;
    });
  }, [development]);

  const favorite = projection?.constructors[0];
  const topDriver = projection?.drivers[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-2xl font-extrabold text-white">
            Constructors&apos; Championship &amp; Company Car Development
          </h1>
          <p className="mt-1 text-sm text-gray-400">
            Monte Carlo championship title odds incorporating chassis/PU architecture, Works vs
            Customer status, pit-crew execution, reliability/DNF rate, and FIA ATR wind-tunnel
            allocation.
          </p>
        </div>
        <button onClick={() => void loadData()} disabled={loading} className="pit-btn-primary">
          <Play className="h-4 w-4" />
          {loading ? "Simulating..." : "Re-Run 600 MC Seasons"}
        </button>
      </div>

      <section className="pit-card grid grid-cols-1 gap-4 p-5 md:grid-cols-3">
        <div>
          <label className="mb-1.5 block font-mono text-[11px] uppercase text-gray-400">
            Technical Regulation Cycle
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
                {era === "2026" ? "2026 PU Reset" : "2025 Current"}
              </button>
            ))}
          </div>
        </div>

        <div>
          <label className="mb-1.5 flex items-center justify-between font-mono text-[11px] uppercase text-gray-400">
            <span>Remaining Grand Prix</span>
            <span className="text-white">{remainingRaces} Races</span>
          </label>
          <input
            type="range"
            min={2}
            max={24}
            value={remainingRaces}
            onChange={(e) => setRemainingRaces(parseInt(e.target.value, 10))}
            className="w-full accent-f1-red"
          />
        </div>

        <div>
          <label className="mb-1.5 flex items-center justify-between font-mono text-[11px] uppercase text-gray-400">
            <span>In-Season Upgrade Intensity</span>
            <span className="text-white">{upgradeIntensity.toFixed(1)}x</span>
          </label>
          <input
            type="range"
            min={0.2}
            max={2.0}
            step={0.2}
            value={upgradeIntensity}
            onChange={(e) => setUpgradeIntensity(parseFloat(e.target.value))}
            onMouseUp={() => void loadData()}
            className="w-full accent-amber-400"
          />
        </div>
      </section>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          label="Title Favorite"
          value={favorite ? favorite.constructor : "—"}
          subtext={
            favorite
              ? `Win Odds: ${(favorite.championship_win_prob * 100).toFixed(1)}% · ${favorite.expected_final_points} exp. pts`
              : ""
          }
          accent="red"
          icon={<Trophy className="h-4 w-4" />}
        />
        <KpiCard
          label="Top Projected Driver"
          value={topDriver ? `${topDriver.driver} (${topDriver.constructor})` : "—"}
          subtext={
            topDriver
              ? `Avg Finish P${topDriver.expected_avg_finish.toFixed(1)} · +${topDriver.expected_points_remaining} pts`
              : ""
          }
          accent="emerald"
        />
        <KpiCard
          label="Works Constructors"
          value={`${standings.filter((s) => s.works_or_customer === "Works").length} / ${standings.length || 11}`}
          subtext={regEra === "2026" ? "11-team grid incl. Audi & Cadillac" : "10-team 2025 grid"}
          accent="blue"
          icon={<Factory className="h-4 w-4" />}
        />
        <KpiCard
          label="FIA ATR Aero Spread"
          value={regEra === "2026" ? "70% → 120%" : "70% → 115%"}
          subtext="Sliding wind-tunnel & CFD cap by WCC rank"
          accent="amber"
          icon={<Wrench className="h-4 w-4" />}
        />
      </section>

      {projection && (
        <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="pit-card p-5">
            <h3 className="text-sm font-bold uppercase tracking-wider text-white">
              Constructors&apos; Championship Win Odds (%)
            </h3>
            <p className="mt-0.5 text-xs text-gray-400">
              {projection.n_sims} Monte Carlo runs over {projection.remaining_races} remaining races
            </p>
            <div className="mt-4 h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={projection.constructors.slice(0, 8).map((c) => ({
                    name: c.constructor,
                    winProb: Number((c.championship_win_prob * 100).toFixed(1)),
                    color: c.team_color,
                  }))}
                  layout="vertical"
                  margin={{ left: 10, right: 20 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#22283A" horizontal={false} />
                  <XAxis type="number" stroke="#9CA3AF" unit="%" tick={{ fill: "#9CA3AF", fontSize: 11 }} />
                  <YAxis type="category" dataKey="name" width={105} stroke="#9CA3AF" tick={{ fill: "#E5E7EB", fontSize: 11 }} />
                  <Tooltip
                    formatter={(v: number) => [`${v}%`, "WCC Win Prob"]}
                    contentStyle={{
                      backgroundColor: "#11141D",
                      borderColor: "#262C3D",
                      borderRadius: 10,
                    }}
                  />
                  <Bar dataKey="winProb" radius={[0, 6, 6, 0]}>
                    {projection.constructors.slice(0, 8).map((c) => (
                      <Cell key={c.constructor} fill={c.team_color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="pit-card p-5">
            <h3 className="text-sm font-bold uppercase tracking-wider text-white">
              In-Season Upgrade Pace Trajectory (s/lap vs Field)
            </h3>
            <p className="mt-0.5 text-xs text-gray-400">
              Lower (more negative) pace offset indicates faster race pace via upgrades + FIA ATR
            </p>
            <div className="mt-4 h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={devChartData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#22283A" />
                  <XAxis dataKey="round" stroke="#9CA3AF" tick={{ fill: "#9CA3AF", fontSize: 11 }} />
                  <YAxis stroke="#9CA3AF" tick={{ fill: "#9CA3AF", fontSize: 11 }} unit="s" />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#11141D",
                      borderColor: "#262C3D",
                      borderRadius: 10,
                      fontSize: 12,
                    }}
                  />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  {development?.teams.slice(0, 6).map((t) => (
                    <Line
                      key={t.constructor}
                      type="monotone"
                      dataKey={t.constructor}
                      stroke={t.team_color}
                      strokeWidth={2.2}
                      dot={false}
                    />
                  ))}
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>
        </section>
      )}

      {/* Company Cars & FIA ATR Matrix */}
      <section className="pit-card overflow-x-auto p-5">
        <h3 className="mb-3 text-sm font-bold uppercase tracking-wider text-white">
          Company Cars Technical Architecture, Pit Ops &amp; FIA ATR Allocation
        </h3>
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-b border-pit-border font-mono uppercase text-gray-400">
              <th className="py-2 pr-3">Constructor</th>
              <th className="py-2 pr-3">Chassis / PU</th>
              <th className="py-2 pr-3">Status</th>
              <th className="py-2 pr-3">FIA ATR</th>
              <th className="py-2 pr-3">Pit Avg</th>
              <th className="py-2 pr-3">DNF %</th>
              <th className="py-2 pr-3">Exp. Pts (P10–P90)</th>
              <th className="py-2">Title Odds</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-pit-border/50 font-mono">
            {(projection?.constructors || []).map((c) => (
              <tr key={c.constructor} className="hover:bg-carbon-light/60">
                <td className="py-2.5 pr-3 font-sans font-semibold text-white">
                  <span className="inline-flex items-center gap-2">
                    <span
                      className="h-3 w-1.5 rounded-full"
                      style={{ backgroundColor: c.team_color }}
                    />
                    {c.constructor}
                  </span>
                </td>
                <td className="py-2.5 pr-3 text-gray-300">
                  {c.chassis} · <span className="text-gray-400">{c.power_unit}</span>
                </td>
                <td className="py-2.5 pr-3">
                  <span
                    className={`rounded px-2 py-0.5 text-[10px] font-bold uppercase ${
                      c.works_or_customer === "Works"
                        ? "bg-f1-red/20 text-f1-red"
                        : "bg-sky-500/20 text-sky-300"
                    }`}
                  >
                    {c.works_or_customer}
                  </span>
                </td>
                <td className="py-2.5 pr-3 text-amber-300">{c.fia_aero_atr_pct}%</td>
                <td className="py-2.5 pr-3 text-gray-200">{c.avg_pit_stop_sec.toFixed(2)}s</td>
                <td className="py-2.5 pr-3 text-gray-300">
                  {(c.reliability_dnf_rate * 100).toFixed(1)}%
                </td>
                <td className="py-2.5 pr-3 text-white">
                  <strong>{c.expected_final_points}</strong>{" "}
                  <span className="text-gray-400">
                    ({c.p10_points}–{c.p90_points})
                  </span>
                </td>
                <td className="py-2.5 font-bold text-emerald-400">
                  {(c.championship_win_prob * 100).toFixed(1)}%
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </section>
    </div>
  );
}
