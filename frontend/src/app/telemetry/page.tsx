"use client";

import { useEffect, useMemo, useState } from "react";
import { CloudRain, Flame, ShieldAlert, Wind } from "lucide-react";
import { api } from "@/lib/api";
import type {
  CircuitSpec,
  SafetyCarPredictResponse,
  TyreDegResponse,
} from "@/lib/types";
import { KpiCard } from "@/components/KpiCard";
import { DegradationChart } from "@/components/DegradationChart";
import { ShapChart } from "@/components/ShapChart";

export default function TelemetryPage() {
  const [circuits, setCircuits] = useState<CircuitSpec[]>([]);
  const [circuit, setCircuit] = useState("bahrain");
  const [trackTemp, setTrackTemp] = useState(34);
  const [gapAhead, setGapAhead] = useState(0.8);
  const [rainfall, setRainfall] = useState(0);

  const [degRes, setDegRes] = useState<TyreDegResponse | null>(null);
  const [scRes, setScRes] = useState<SafetyCarPredictResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .metrics()
      .then((res) => setCircuits(res.circuits))
      .catch(() => {});
  }, []);

  useEffect(() => {
    let active = true;
    const spec = circuits.find((c) => c.key === circuit);
    Promise.all([
      api.predictTyreDeg({
        circuit,
        compounds: rainfall > 0 ? ["SOFT", "MEDIUM", "INTERMEDIATE"] : ["SOFT", "MEDIUM", "HARD"],
        max_tyre_age: 32,
        track_temp: trackTemp,
        rainfall,
        gap_ahead: gapAhead,
      }),
      api.predictSafetyCar({
        circuit,
        lap_number: Math.round((spec?.total_laps || 57) * 0.45),
        total_laps: spec?.total_laps || 57,
        rainfall,
        track_temp: trackTemp,
        close_pack_ratio: gapAhead < 1.2 ? 0.55 : 0.28,
      }),
    ])
      .then(([deg, sc]) => {
        if (!active) return;
        setDegRes(deg);
        setScRes(sc);
        setError(null);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to query telemetry models");
      });
    return () => {
      active = false;
    };
  }, [circuit, trackTemp, gapAhead, rainfall, circuits]);

  const degChartData = useMemo(() => {
    if (!degRes) return [];
    const keys = Object.keys(degRes.curves);
    const len = degRes.curves[keys[0]]?.length || 0;
    const rows = [];
    for (let i = 0; i < len; i++) {
      const row: Record<string, number> = { tyre_age: i + 1 };
      for (const k of keys) {
        row[k] = degRes.curves[k][i]?.cumulative_deg_sec ?? 0;
      }
      rows.push(row);
    }
    return rows;
  }, [degRes]);

  const lapPaceData = useMemo(() => {
    if (!degRes) return [];
    const keys = Object.keys(degRes.curves);
    const len = degRes.curves[keys[0]]?.length || 0;
    const rows = [];
    for (let i = 0; i < len; i++) {
      const row: Record<string, number> = { tyre_age: i + 1 };
      for (const k of keys) {
        row[k] = degRes.curves[k][i]?.predicted_lap_time_sec ?? 0;
      }
      rows.push(row);
    }
    return rows;
  }, [degRes]);

  const streetCircuits = circuits.filter((c) => c.is_street);
  const permCircuits = circuits.filter((c) => !c.is_street);
  const avgStreetSc = streetCircuits.length
    ? (streetCircuits.reduce((a, b) => a + b.sc_base_rate, 0) / streetCircuits.length) * 100
    : 68;
  const avgPermSc = permCircuits.length
    ? (permCircuits.reduce((a, b) => a + b.sc_base_rate, 0) / permCircuits.length) * 100
    : 39;

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-extrabold text-white">Telemetry &amp; SHAP Explainability</h1>
        <p className="mt-1 text-sm text-gray-400">
          Model-driven tyre degradation curves, dirty-air aero loss, dry-to-inter weather crossover,
          street vs permanent circuit profiles, and TreeExplainer SHAP attribution.
        </p>
      </div>

      <section className="pit-card grid grid-cols-1 gap-4 p-5 md:grid-cols-4">
        <div>
          <label className="mb-1.5 block font-mono text-[11px] uppercase text-gray-400">
            Circuit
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
          <label className="mb-1.5 flex items-center justify-between font-mono text-[11px] uppercase text-gray-400">
            <span className="flex items-center gap-1">
              <Flame className="h-3.5 w-3.5 text-amber-400" /> Track Temp
            </span>
            <span className="text-white">{trackTemp}°C</span>
          </label>
          <input
            type="range"
            min={15}
            max={52}
            value={trackTemp}
            onChange={(e) => setTrackTemp(parseInt(e.target.value, 10))}
            className="w-full accent-f1-red"
          />
        </div>

        <div>
          <label className="mb-1.5 flex items-center justify-between font-mono text-[11px] uppercase text-gray-400">
            <span className="flex items-center gap-1">
              <Wind className="h-3.5 w-3.5 text-sky-400" /> Gap Ahead
            </span>
            <span className="text-white">{gapAhead.toFixed(1)}s</span>
          </label>
          <input
            type="range"
            min={0.3}
            max={4.0}
            step={0.1}
            value={gapAhead}
            onChange={(e) => setGapAhead(parseFloat(e.target.value))}
            className="w-full accent-f1-red"
          />
        </div>

        <div>
          <label className="mb-1.5 flex items-center justify-between font-mono text-[11px] uppercase text-gray-400">
            <span className="flex items-center gap-1">
              <CloudRain className="h-3.5 w-3.5 text-emerald-400" /> Surface Rain
            </span>
            <span className="text-white">{rainfall === 0 ? "Dry" : `${Math.round(rainfall * 100)}%`}</span>
          </label>
          <input
            type="range"
            min={0}
            max={1}
            step={0.25}
            value={rainfall}
            onChange={(e) => setRainfall(parseFloat(e.target.value))}
            className="w-full accent-sky-400"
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
          label="Dirty-Air Aero Penalty"
          value={degRes ? `+${degRes.dirty_air_penalty_sec.toFixed(3)}s/lap` : "—"}
          subtext={gapAhead < 1.2 ? "Inside 1.2s turbulent wake" : "Clean air running"}
          accent={gapAhead < 1.2 ? "red" : "emerald"}
          icon={<Wind className="h-4 w-4" />}
        />
        <KpiCard
          label="Circuit Type"
          value={degRes ? (degRes.is_street ? "STREET" : "PERMANENT") : "—"}
          subtext={`Street avg SC: ${avgStreetSc.toFixed(0)}% vs Perm: ${avgPermSc.toFixed(0)}%`}
          accent={degRes?.is_street ? "amber" : "blue"}
        />
        <KpiCard
          label="Calibrated SC/VSC Lap Risk"
          value={scRes ? `${(scRes.lap_sc_vsc_probability * 100).toFixed(2)}%` : "—"}
          subtext={
            scRes
              ? `Remaining race risk: ${(scRes.remaining_race_sc_probability * 100).toFixed(1)}%`
              : "Platt-calibrated hazard"
          }
          accent="amber"
          icon={<ShieldAlert className="h-4 w-4" />}
        />
        <KpiCard
          label="SC Calibration Brier"
          value={scRes ? scRes.brier_score.toFixed(4) : "—"}
          subtext="Out-of-sample 2025 season holdout"
          accent="emerald"
        />
      </section>

      <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <DegradationChart
          title="Cumulative Tyre Degradation Curve (ML Ensemble)"
          subtitle="Time lost relative to lap-1 grip on fresh compound as tyre age climbs toward cliff"
          data={degChartData}
          xKey="tyre_age"
          xLabel="Tyre Age (Laps)"
          yLabel="Cumulative Loss (s)"
          series={
            rainfall > 0
              ? [
                  { key: "SOFT", label: "Soft (Dry Slick)", color: "#FF2E2E" },
                  { key: "MEDIUM", label: "Medium (Dry Slick)", color: "#FFD600" },
                  { key: "INTERMEDIATE", label: "Intermediate", color: "#22C55E" },
                ]
              : [
                  { key: "SOFT", label: "Soft", color: "#FF2E2E" },
                  { key: "MEDIUM", label: "Medium", color: "#FFD600" },
                  { key: "HARD", label: "Hard", color: "#E5E7EB" },
                ]
          }
        />

        <DegradationChart
          title="Predicted Absolute Lap Time vs Tyre Age"
          subtitle="Combines base compound grip, thermal degradation, fuel burn, and weather state"
          data={lapPaceData}
          xKey="tyre_age"
          xLabel="Tyre Age (Laps)"
          yLabel="Predicted Lap Time (s)"
          series={
            rainfall > 0
              ? [
                  { key: "SOFT", label: "Soft", color: "#FF2E2E" },
                  { key: "MEDIUM", label: "Medium", color: "#FFD600" },
                  { key: "INTERMEDIATE", label: "Intermediate", color: "#22C55E" },
                ]
              : [
                  { key: "SOFT", label: "Soft", color: "#FF2E2E" },
                  { key: "MEDIUM", label: "Medium", color: "#FFD600" },
                  { key: "HARD", label: "Hard", color: "#E5E7EB" },
                ]
          }
        />
      </section>

      <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7">
          {degRes && <ShapChart features={degRes.shap_importance} />}
        </div>

        <div className="pit-card overflow-x-auto p-5 lg:col-span-5">
          <h3 className="mb-3 text-sm font-bold uppercase tracking-wider text-white">
            Street vs Permanent Circuit Matrix
          </h3>
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-pit-border font-mono uppercase text-gray-400">
                <th className="py-2 pr-3">Circuit</th>
                <th className="py-2 pr-3">Type</th>
                <th className="py-2 pr-3">Pit Loss</th>
                <th className="py-2 pr-3">Deg</th>
                <th className="py-2">SC Rate</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-pit-border/50 font-mono">
              {circuits.slice(0, 10).map((c) => (
                <tr key={c.key} className="hover:bg-carbon-light/60">
                  <td className="py-2 pr-3 font-sans font-medium text-white">{c.name}</td>
                  <td className="py-2 pr-3">
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-bold uppercase ${
                        c.is_street
                          ? "bg-amber-500/20 text-amber-300"
                          : "bg-sky-500/20 text-sky-300"
                      }`}
                    >
                      {c.is_street ? "Street" : "Perm"}
                    </span>
                  </td>
                  <td className="py-2 pr-3 text-gray-300">{c.pit_loss_sec.toFixed(1)}s</td>
                  <td className="py-2 pr-3 text-gray-300">{c.tyre_stress.toFixed(2)}x</td>
                  <td className="py-2 text-f1-red font-semibold">
                    {(c.sc_base_rate * 100).toFixed(0)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
