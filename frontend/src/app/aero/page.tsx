"use client";

import { useEffect, useState } from "react";
import { AlertTriangle, Flame, Gauge, Info, Wind } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "@/lib/api";
import type { AeroLapSimResponse } from "@/lib/types";
import { KpiCard } from "@/components/KpiCard";

const CIRCUIT_OPTIONS = [
  { key: "bahrain", name: "Bahrain International Circuit" },
  { key: "monza", name: "Autodromo Nazionale Monza" },
  { key: "monaco", name: "Circuit de Monaco" },
  { key: "silverstone", name: "Silverstone Grand Prix Circuit" },
  { key: "singapore", name: "Marina Bay Street Circuit" },
  { key: "spa", name: "Circuit de Spa-Francorchamps" },
];

export default function AeroThermalPage() {
  const [circuit, setCircuit] = useState("bahrain");
  const [era, setEra] = useState<"2018-2025" | "2026">("2026");
  const [thetaF, setThetaF] = useState(0.5);
  const [thetaR, setThetaR] = useState(0.5);
  const [etaC, setEtaC] = useState(0.55);
  const [alpha, setAlpha] = useState(0.8);

  const [data, setData] = useState<AeroLapSimResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    api
      .aeroLapSim({
        circuit,
        era,
        theta_f: thetaF,
        theta_r: thetaR,
        eta_c: etaC,
        alpha,
      })
      .then((res) => {
        if (!active) return;
        setData(res);
        setError(null);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to run QSS Aero/Thermal simulation");
      });
    return () => {
      active = false;
    };
  }, [circuit, era, thetaF, thetaR, etaC, alpha]);

  const s = data?.summary;
  const marginPct = s ? Math.min(100, Math.max(0, ((s.t_limit_c - s.peak_temp_c + 25) / 55) * 100)) : 50;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-extrabold text-white">
          Aero/Thermal Quasi-Steady-State Lap Simulator
        </h1>
        <p className="mt-1 text-sm text-gray-400">
          Lumped aero-balance polar coupled with a forward/backward QSS lap solver and 1-node PU
          thermal ODE constraint (max T ≤ T_lim).
        </p>
      </div>

      {/* Honest Surrogate Framing Notice */}
      <div className="flex items-start gap-3 rounded-xl border border-sky-500/30 bg-sky-500/5 p-3.5 text-xs text-sky-200">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-sky-400" />
        <span>
          <strong>Model Framing:</strong>{" "}
          {data?.model_framing ||
            "Lumped aero-balance surrogate calibrated to circuit speed traps and corner speed minima (not full 3D CFD or multi-node thermal FEA)."}
        </span>
      </div>

      {/* Controls */}
      <section className="pit-card grid grid-cols-1 gap-5 p-5 md:grid-cols-2 lg:grid-cols-3">
        <div>
          <label className="mb-1.5 block font-mono text-[11px] uppercase text-gray-400">
            Circuit Curvature Profile
          </label>
          <select
            value={circuit}
            onChange={(e) => setCircuit(e.target.value)}
            className="pit-input w-full"
          >
            {CIRCUIT_OPTIONS.map((c) => (
              <option key={c.key} value={c.key}>
                {c.name}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="mb-1.5 block font-mono text-[11px] uppercase text-gray-400">
            Aerodynamic Regulation Era
          </label>
          <div className="grid grid-cols-2 gap-1.5 rounded-lg border border-pit-border bg-obsidian p-1">
            {(["2018-2025", "2026"] as const).map((eKey) => (
              <button
                key={eKey}
                type="button"
                onClick={() => setEra(eKey)}
                className={`rounded-md py-1.5 font-mono text-xs font-semibold transition ${
                  era === eKey ? "bg-f1-red text-white" : "text-gray-400 hover:text-white"
                }`}
              >
                {eKey === "2026" ? "2026 Active (No MGU-H)" : "2025 DRS + MGU-H"}
              </button>
            ))}
          </div>
        </div>

        <div>
          <label className="mb-1.5 flex items-center justify-between font-mono text-[11px] uppercase text-gray-400">
            <span>{era === "2026" ? "Active Aero Straight Aggression (α)" : "DRS Deployment Aggression (α)"}</span>
            <span className="text-white">{(alpha * 100).toFixed(0)}%</span>
          </label>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={alpha}
            onChange={(e) => setAlpha(parseFloat(e.target.value))}
            className="w-full accent-sky-400"
          />
        </div>

        <div>
          <label className="mb-1.5 flex items-center justify-between font-mono text-[11px] uppercase text-gray-400">
            <span>Front Wing Flap (θ_f)</span>
            <span className="text-white">{thetaF.toFixed(2)}</span>
          </label>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={thetaF}
            onChange={(e) => setThetaF(parseFloat(e.target.value))}
            className="w-full accent-f1-red"
          />
        </div>

        <div>
          <label className="mb-1.5 flex items-center justify-between font-mono text-[11px] uppercase text-gray-400">
            <span>Rear Wing Angle (θ_r)</span>
            <span className="text-white">{thetaR.toFixed(2)}</span>
          </label>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={thetaR}
            onChange={(e) => setThetaR(parseFloat(e.target.value))}
            className="w-full accent-f1-red"
          />
        </div>

        <div>
          <label className="mb-1.5 flex items-center justify-between font-mono text-[11px] uppercase text-gray-400">
            <span className="flex items-center gap-1">
              <Flame className="h-3.5 w-3.5 text-amber-400" /> Cooling Opening (η_c)
            </span>
            <span className="text-white">{(etaC * 100).toFixed(0)}%</span>
          </label>
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={etaC}
            onChange={(e) => setEtaC(parseFloat(e.target.value))}
            className="w-full accent-amber-400"
          />
        </div>
      </section>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      {s && (
        <>
          <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <KpiCard
              label="QSS Lap Time (Δt_aero)"
              value={`${s.lap_time_sec.toFixed(2)}s`}
              subtext={`vs Nominal: ${s.delta_t_aero_sec >= 0 ? "+" : ""}${s.delta_t_aero_sec.toFixed(3)}s`}
              accent={s.delta_t_aero_sec <= 0 ? "emerald" : "red"}
              icon={<Gauge className="h-4 w-4" />}
            />
            <KpiCard
              label="Speed Trap / Min Corner"
              value={`${s.speed_trap_kmh.toFixed(0)} / ${s.min_corner_kmh.toFixed(0)} km/h`}
              subtext={`Mean lap speed: ${s.mean_speed_kmh.toFixed(1)} km/h`}
              accent="blue"
              icon={<Wind className="h-4 w-4" />}
            />
            <KpiCard
              label="Aero Polar (L/D · Balance)"
              value={`${s.l_over_d.toFixed(2)} · ${s.front_balance_pct.toFixed(1)}% F`}
              subtext={`C_L=${s.cl_corner.toFixed(2)} · C_D corner=${s.cd_corner.toFixed(2)} / str=${s.cd_straight.toFixed(2)}`}
              accent="neutral"
            />
            <KpiCard
              label="Peak PU Temp & Margin"
              value={`${s.peak_temp_c.toFixed(1)}°C`}
              subtext={
                s.thermal_constraint_violated
                  ? `OVERHEAT: +${s.thermal_violation_c.toFixed(1)}°C over ${s.t_limit_c}°C limit!`
                  : `Safe margin: +${s.thermal_margin_c.toFixed(1)}°C below ${s.t_limit_c}°C`
              }
              accent={s.thermal_constraint_violated ? "red" : "emerald"}
              icon={s.thermal_constraint_violated ? <AlertTriangle className="h-4 w-4" /> : <Flame className="h-4 w-4" />}
            />
          </section>

          {/* Thermal Margin Gauge */}
          <section className="pit-card p-5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-sm font-bold uppercase tracking-wider text-white">
                  PU Thermal Constraint Gauge (g₁: max T(t) ≤ {s.t_limit_c}°C)
                </h3>
                <p className="text-xs text-gray-400">
                  Tighter cooling louvres reduce drag C_D(η_c) but starve radiator rejection h₀(1 + γ·η_c)ρvA
                </p>
              </div>
              <span
                className={`rounded-full px-3 py-1 font-mono text-xs font-bold uppercase ${
                  s.thermal_constraint_violated
                    ? "bg-rose-500/20 text-rose-400 border border-rose-500/40"
                    : "bg-emerald-500/20 text-emerald-400 border border-emerald-500/40"
                }`}
              >
                {s.thermal_constraint_violated
                  ? `VIOLATED (+${s.thermal_violation_c.toFixed(1)}°C)`
                  : `FEASIBLE (+${s.thermal_margin_c.toFixed(1)}°C MARGIN)`}
              </span>
            </div>
            <div className="mt-3 h-3 w-full overflow-hidden rounded-full bg-obsidian border border-pit-border">
              <div
                style={{ width: `${marginPct}%` }}
                className={`h-full transition-all ${
                  s.thermal_constraint_violated
                    ? "bg-rose-500"
                    : s.thermal_margin_c < 5
                    ? "bg-amber-400"
                    : "bg-emerald-400"
                }`}
              />
            </div>
          </section>

          {/* Speed vs Distance with Corner Markers */}
          <section className="pit-card p-5">
            <h3 className="text-sm font-bold uppercase tracking-wider text-white">
              QSS Speed Trace vs. Distance ({data?.circuit_name})
            </h3>
            <p className="mt-0.5 text-xs text-gray-400">
              Grip-limited cornering, forward traction/power acceleration, and backward braking passes
            </p>
            <div className="mt-4 h-72 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={data?.trace || []} margin={{ top: 14, right: 16, left: 4, bottom: 16 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#22283A" />
                  <XAxis
                    dataKey="distance_m"
                    stroke="#9CA3AF"
                    tick={{ fill: "#9CA3AF", fontSize: 11 }}
                    unit="m"
                  />
                  <YAxis
                    stroke="#9CA3AF"
                    tick={{ fill: "#9CA3AF", fontSize: 11 }}
                    unit=" km/h"
                    width={72}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#11141D",
                      borderColor: "#262C3D",
                      borderRadius: 10,
                      fontSize: 12,
                    }}
                  />
                  {(data?.corners || []).map((c) => (
                    <ReferenceLine
                      key={c.name}
                      x={c.s_mid_m}
                      stroke="#334155"
                      strokeDasharray="3 3"
                      label={{ value: c.name.split(" ")[0], fill: "#94A3B8", fontSize: 9, position: "top" }}
                    />
                  ))}
                  <Line
                    type="monotone"
                    dataKey="speed_kmh"
                    name="Speed (km/h)"
                    stroke="#E10600"
                    strokeWidth={2.2}
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </section>

          {/* Lumped PU Thermal Trace */}
          <section className="pit-card p-5">
            <h3 className="text-sm font-bold uppercase tracking-wider text-white">
              Lumped PU Thermal ODE Trace vs. Distance
            </h3>
            <p className="mt-0.5 text-xs text-gray-400">
              Cyclic steady-state temperature T(s) integrated along the QSS speed &amp; throttle trace
            </p>
            <div className="mt-4 h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={data?.trace || []} margin={{ top: 12, right: 16, left: 4, bottom: 16 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#22283A" />
                  <XAxis dataKey="distance_m" stroke="#9CA3AF" tick={{ fill: "#9CA3AF", fontSize: 11 }} unit="m" />
                  <YAxis
                    stroke="#9CA3AF"
                    tick={{ fill: "#9CA3AF", fontSize: 11 }}
                    domain={["auto", "auto"]}
                    unit="°C"
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "#11141D",
                      borderColor: "#262C3D",
                      borderRadius: 10,
                      fontSize: 12,
                    }}
                  />
                  <ReferenceLine
                    y={s.t_limit_c}
                    stroke="#EF4444"
                    strokeWidth={2}
                    strokeDasharray="5 5"
                    label={{ value: `T_lim ${s.t_limit_c}°C`, fill: "#F87171", fontSize: 11, position: "right" }}
                  />
                  <Line
                    type="monotone"
                    dataKey="temp_c"
                    name="PU Temp (°C)"
                    stroke="#F59E0B"
                    strokeWidth={2.3}
                    dot={false}
                  />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
