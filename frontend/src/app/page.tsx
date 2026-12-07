"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import {
  Activity,
  ArrowRight,
  Compass,
  Cpu,
  Gauge,
  Layers,
  ShieldAlert,
  Trophy,
} from "lucide-react";
import { api } from "@/lib/api";
import type {
  CircuitSpec,
  MetricsApiResponse,
  SafetyCarPredictResponse,
  StrategyComparisonResponse,
} from "@/lib/types";
import { KpiCard } from "@/components/KpiCard";
import { StintTimeline } from "@/components/StintTimeline";
import { ShapChart } from "@/components/ShapChart";

const DRIVERS = [
  { code: "NOR", name: "Lando Norris", team: "McLaren", pace: -0.44 },
  { code: "VER", name: "Max Verstappen", team: "Red Bull", pace: -0.38 },
  { code: "LEC", name: "Charles Leclerc", team: "Ferrari", pace: -0.35 },
  { code: "HAM", name: "Lewis Hamilton", team: "Ferrari", pace: -0.31 },
  { code: "RUS", name: "George Russell", team: "Mercedes", pace: -0.22 },
  { code: "ALO", name: "Fernando Alonso", team: "Aston Martin", pace: 0.24 },
];

export default function PitWallOverviewPage() {
  const [metricsData, setMetricsData] = useState<MetricsApiResponse | null>(null);
  const [circuit, setCircuit] = useState("bahrain");
  const [driverCode, setDriverCode] = useState("NOR");
  const [strategy, setStrategy] = useState<StrategyComparisonResponse | null>(null);
  const [scPred, setScPred] = useState<SafetyCarPredictResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api
      .metrics()
      .then((res) => setMetricsData(res))
      .catch((err) => setError(err instanceof Error ? err.message : "Failed to load API metrics"));
  }, []);

  useEffect(() => {
    let active = true;
    setLoading(true);
    const driver = DRIVERS.find((d) => d.code === driverCode) ?? DRIVERS[0];
    const selectedCircuit: CircuitSpec | undefined = metricsData?.circuits.find(
      (c) => c.key === circuit
    );

    Promise.all([
      api.simulateStrategy({
        circuit,
        start_compound: "MEDIUM",
        grid_position: 3,
        rainfall_mode: "dry",
        gap_ahead_init: 1.4,
        constructor_pace_offset: driver.pace,
        reg_era: "2022-2025",
      }),
      api.predictSafetyCar({
        circuit,
        lap_number: Math.round((selectedCircuit?.total_laps || 57) * 0.4),
        total_laps: selectedCircuit?.total_laps || 57,
        rainfall: 0,
        track_temp: selectedCircuit?.default_track_temp || 32,
      }),
    ])
      .then(([stratRes, scRes]) => {
        if (!active) return;
        setStrategy(stratRes);
        setScPred(scRes);
        setError(null);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Unable to reach FastAPI backend");
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [circuit, driverCode, metricsData?.circuits]);

  const m = metricsData?.metrics;
  const lapMae = m?.lap_time_model?.ensemble.mae_sec;
  const lapR2 = m?.lap_time_model?.ensemble.r2;
  const scBrier = m?.safety_car_model?.brier_score;
  const rlBench = m?.rl_benchmark;

  return (
    <div className="space-y-6">
      <section className="pit-card relative overflow-hidden p-6">
        <div className="absolute right-0 top-0 h-full w-1/3 bg-gradient-to-l from-f1-red/10 to-transparent pointer-events-none" />
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
          <div>
            <div className="inline-flex items-center gap-2 rounded-full border border-f1-red/40 bg-f1-red/10 px-3 py-1 font-mono text-[11px] font-semibold uppercase tracking-wider text-f1-red">
              <Activity className="h-3.5 w-3.5" />
              Live Pit Wall Telemetry Command
            </div>
            <h1 className="mt-3 text-2xl font-extrabold tracking-tight text-white sm:text-3xl">
              Formula-1 Pit Strategist
            </h1>
            <p className="mt-1.5 max-w-2xl text-sm text-gray-400">
              Decoupled ML &amp; Reinforcement Learning pit-wall platform combining LightGBM +
              XGBoost tyre degradation, calibrated Safety Car hazard modeling, and FIA-compliant
              MaskablePPO pit strategy optimization.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div>
              <label className="mb-1 block font-mono text-[10px] uppercase text-gray-400">
                Grand Prix Circuit
              </label>
              <select
                value={circuit}
                onChange={(e) => setCircuit(e.target.value)}
                className="pit-input min-w-[190px]"
              >
                {(metricsData?.circuits || [
                  { key: "bahrain", name: "Bahrain Grand Prix" },
                  { key: "silverstone", name: "British Grand Prix" },
                  { key: "monaco", name: "Monaco Grand Prix" },
                  { key: "singapore", name: "Singapore Grand Prix" },
                ]).map((c) => (
                  <option key={c.key} value={c.key}>
                    {c.name}
                  </option>
                ))}
              </select>
            </div>

            <div>
              <label className="mb-1 block font-mono text-[10px] uppercase text-gray-400">
                Driver Telemetry
              </label>
              <select
                value={driverCode}
                onChange={(e) => setDriverCode(e.target.value)}
                className="pit-input min-w-[180px]"
              >
                {DRIVERS.map((d) => (
                  <option key={d.code} value={d.code}>
                    {d.code} — {d.team}
                  </option>
                ))}
              </select>
            </div>
          </div>
        </div>
      </section>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
          Backend connection warning: {error}. Start FastAPI on{" "}
          <code className="font-mono">http://localhost:8000</code> to stream live predictions.
        </div>
      )}

      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <KpiCard
          label="Lap-Time Ensemble MAE"
          value={lapMae !== undefined ? `${lapMae.toFixed(3)}s` : "—"}
          subtext={
            lapR2 !== undefined
              ? `${m?.lap_time_model?.test_season ?? 2026} Holdout R² = ${lapR2.toFixed(4)} (Zero-Leakage)`
              : "LightGBM + XGBoost clean laps"
          }
          accent="red"
          icon={<Gauge className="h-4 w-4" />}
        />
        <KpiCard
          label="Calibrated SC Brier Score"
          value={scBrier !== undefined ? scBrier.toFixed(4) : "—"}
          subtext={
            scPred
              ? `${circuit.toUpperCase()} remaining SC risk: ${(scPred.remaining_race_sc_probability * 100).toFixed(1)}%`
              : "Platt-calibrated Safety Car hazard"
          }
          accent="amber"
          icon={<ShieldAlert className="h-4 w-4" />}
        />
        <KpiCard
          label="MaskablePPO vs 1-Stop"
          value={
            rlBench
              ? `${rlBench.ppo_gain_vs_1stop_sec >= 0 ? "+" : ""}${rlBench.ppo_gain_vs_1stop_sec.toFixed(2)}s`
              : "—"
          }
          subtext={
            rlBench
              ? `${rlBench.eval_seeds}-seed benchmark · ${(rlBench.two_compound_compliance_rate * 100).toFixed(0)}% FIA legal`
              : "RL pit strategy gain"
          }
          accent="emerald"
          icon={<Cpu className="h-4 w-4" />}
        />
        <KpiCard
          label="Recommended Race Call"
          value={strategy ? strategy.recommended_strategy : loading ? "Computing..." : "—"}
          subtext={
            strategy
              ? `${strategy.total_laps} laps · Pit loss ${strategy.pit_loss_sec.toFixed(1)}s (${strategy.is_street ? "Street" : "Permanent"})`
              : "Evaluating strategies"
          }
          accent="blue"
          icon={<Layers className="h-4 w-4" />}
        />
      </section>

      {strategy && (
        <StintTimeline strategies={strategy.strategies} totalLaps={strategy.total_laps} />
      )}

      <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7">
          {metricsData?.shap_importance && (
            <ShapChart features={metricsData.shap_importance} />
          )}
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:col-span-5">
          {[
            {
              href: "/strategy",
              title: "Interactive Strategy Lab",
              desc: "Compare MaskablePPO vs DP vs 1/2-Stop with What-If Safety Car Lap X & weather.",
              icon: Layers,
            },
            {
              href: "/telemetry",
              title: "Telemetry & SHAP",
              desc: "Inspect compound degradation curves, dirty-air loss, street risk, and SHAP drivers.",
              icon: Gauge,
            },
            {
              href: "/planner",
              title: "Next Race Planner",
              desc: "100-seed Monte Carlo top-3 strategy ranking & driver finishing probabilities.",
              icon: Compass,
            },
            {
              href: "/constructors",
              title: "Constructors' Ops",
              desc: "Championship odds, Works vs Customer cars, upgrade deltas & FIA ATR aero share.",
              icon: Trophy,
            },
          ].map(({ href, title, desc, icon: Icon }) => (
            <Link
              key={href}
              href={href}
              className="pit-card group flex flex-col justify-between p-5 transition hover:border-f1-red/70 hover:bg-carbon-light"
            >
              <div>
                <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-f1-red/15 text-f1-red">
                  <Icon className="h-4 w-4" />
                </div>
                <h3 className="mt-3 text-sm font-bold text-white group-hover:text-f1-red">
                  {title}
                </h3>
                <p className="mt-1 text-xs leading-relaxed text-gray-400">{desc}</p>
              </div>
              <div className="mt-4 inline-flex items-center gap-1 font-mono text-[11px] font-semibold uppercase text-gray-300 group-hover:text-white">
                Open Module <ArrowRight className="h-3.5 w-3.5 transition group-hover:translate-x-0.5" />
              </div>
            </Link>
          ))}
        </div>
      </section>
    </div>
  );
}
