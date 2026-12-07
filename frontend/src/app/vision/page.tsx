"use client";

import { useEffect, useState } from "react";
import { AlertOctagon, Ban, Camera, Eye, ShieldAlert, Upload } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { api } from "@/lib/api";
import type { VisionAnalyzeResponse, VisionEvalResponse } from "@/lib/types";
import { KpiCard } from "@/components/KpiCard";

const DEMO_SCENARIOS = [
  { key: "clean_drs_straight", label: "Clean Straight (Wing Open)" },
  { key: "2026_active_straight", label: "2026 Active Straight (X-Mode)" },
  { key: "apex_corner", label: "High-Curvature Apex Corner" },
  { key: "braking_zone", label: "Heavy Braking Zone" },
  { key: "blurred_wet_spray", label: "Blurred Wet Spray (Abstain Trigger)" },
  { key: "glare_overexposed", label: "Overexposed Glare (Abstain Trigger)" },
];

export default function VisionQualityGatePage() {
  const [scenario, setScenario] = useState("clean_drs_straight");
  const [era, setEra] = useState<"2018-2025" | "2026">("2026");
  const [threshold, setThreshold] = useState(0.52);

  const [analysis, setAnalysis] = useState<VisionAnalyzeResponse | null>(null);
  const [evalData, setEvalData] = useState<VisionEvalResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const runDemoFrame = async (scen = scenario, selectedEra = era, thr = threshold) => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.visionAnalyze({
        demo_scenario: scen,
        era: selectedEra,
        quality_threshold: thr,
        include_preview: true,
      });
      setAnalysis(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Vision analysis failed");
    } finally {
      setLoading(false);
    }
  };

  const handleFileUpload = (file: File | null) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = async () => {
      const b64 = typeof reader.result === "string" ? reader.result : null;
      if (!b64) return;
      setLoading(true);
      setError(null);
      try {
        const res = await api.visionAnalyze({
          image_base64: b64,
          era,
          quality_threshold: threshold,
          include_preview: true,
        });
        setAnalysis(res);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to analyze uploaded frame");
      } finally {
        setLoading(false);
      }
    };
    reader.readAsDataURL(file);
  };

  useEffect(() => {
    void runDemoFrame();
    api
      .visionEval()
      .then((res) => setEvalData(res))
      .catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-2xl font-extrabold text-white">
          Computer Vision Quality-Gate &amp; Sensor-Fusion Ablation
        </h1>
        <p className="mt-1 text-sm text-gray-400">
          Classical OpenCV rear-wing state, uncalibrated Monte Carlo curvature, Farnebäck optical
          flow corner phase, selective abstention gate, and 3-way fusion ablation under telemetry
          dropout.
        </p>
      </div>

      {/* Controls */}
      <section className="pit-card grid grid-cols-1 gap-4 p-5 md:grid-cols-4">
        <div>
          <label className="mb-1.5 block font-mono text-[11px] uppercase text-gray-400">
            Demo Onboard Scenario
          </label>
          <select
            value={scenario}
            onChange={(e) => {
              setScenario(e.target.value);
              void runDemoFrame(e.target.value, era, threshold);
            }}
            className="pit-input w-full"
          >
            {DEMO_SCENARIOS.map((s) => (
              <option key={s.key} value={s.key}>
                {s.label}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="mb-1.5 block font-mono text-[11px] uppercase text-gray-400">
            Wing Regulation Era
          </label>
          <div className="grid grid-cols-2 gap-1.5 rounded-lg border border-pit-border bg-obsidian p-1">
            {(["2018-2025", "2026"] as const).map((eKey) => (
              <button
                key={eKey}
                type="button"
                onClick={() => {
                  setEra(eKey);
                  void runDemoFrame(scenario, eKey, threshold);
                }}
                className={`rounded-md py-1.5 font-mono text-xs font-semibold transition ${
                  era === eKey ? "bg-f1-red text-white" : "text-gray-400 hover:text-white"
                }`}
              >
                {eKey === "2026" ? "2026 Active" : "2018–2025 DRS"}
              </button>
            ))}
          </div>
        </div>

        <div>
          <label className="mb-1.5 flex justify-between font-mono text-[11px] uppercase text-gray-400">
            <span>Abstention Gate Threshold</span>
            <span className="text-white">{threshold.toFixed(2)}</span>
          </label>
          <input
            type="range"
            min={0.25}
            max={0.85}
            step={0.03}
            value={threshold}
            onChange={(e) => setThreshold(parseFloat(e.target.value))}
            onMouseUp={() => void runDemoFrame(scenario, era, threshold)}
            className="w-full accent-f1-red"
          />
        </div>

        <div className="flex flex-col justify-end gap-2">
          <button
            onClick={() => void runDemoFrame()}
            disabled={loading}
            className="pit-btn-primary w-full"
          >
            <Camera className="h-4 w-4" />
            {loading ? "Analyzing..." : "Run Demo Frame"}
          </button>
          <label className="inline-flex cursor-pointer items-center justify-center gap-2 rounded-lg border border-pit-border bg-obsidian px-3 py-1.5 text-xs font-semibold text-gray-200 hover:bg-carbon-light">
            <Upload className="h-3.5 w-3.5" />
            Upload PNG/JPG Frame
            <input
              type="file"
              accept="image/png,image/jpeg"
              className="hidden"
              onChange={(e) => handleFileUpload(e.target.files?.[0] ?? null)}
            />
          </label>
        </div>
      </section>

      {error && (
        <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-200">
          {error}
        </div>
      )}

      {/* Annotated Frame + Diagnostics Card */}
      {analysis && (
        <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="pit-card p-5 lg:col-span-5">
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-sm font-bold uppercase tracking-wider text-white">
                Onboard Frame &amp; Quality Gate
              </h3>
              <span
                className={`rounded-full px-2.5 py-0.5 font-mono text-[11px] font-bold uppercase ${
                  analysis.abstain
                    ? "bg-rose-500/20 text-rose-400 border border-rose-500/40"
                    : "bg-emerald-500/20 text-emerald-400 border border-emerald-500/40"
                }`}
              >
                {analysis.abstain ? "ABSTAINED" : "ACCEPTED"}
              </span>
            </div>

            <div className="relative overflow-hidden rounded-xl border border-pit-border bg-obsidian">
              {analysis.frame_preview_b64 ? (
                // eslint-disable-next-line @next/next/no-img-element
                <img
                  src={analysis.frame_preview_b64}
                  alt="Analyzed F1 onboard frame"
                  className="h-56 w-full object-cover"
                />
              ) : (
                <div className="flex h-56 items-center justify-center text-xs text-gray-500">
                  No frame preview
                </div>
              )}

              {analysis.abstain && (
                <div className="absolute inset-0 flex flex-col items-center justify-center bg-rose-950/75 p-4 text-center backdrop-blur-[2px]">
                  <Ban className="h-9 w-9 text-rose-400" />
                  <span className="mt-2 font-mono text-base font-black uppercase tracking-widest text-rose-200">
                    ABSTAINED
                  </span>
                  <p className="mt-1 max-w-xs text-xs text-rose-100">
                    {analysis.abstain_reason || "Frame failed selective quality gate."}
                  </p>
                </div>
              )}
            </div>

            {/* Blur / Streak / Contrast / Occlusion Gauges */}
            <div className="mt-4 grid grid-cols-2 gap-3 font-mono text-xs">
              {[
                { label: "Quality Score", val: `${(analysis.quality.quality_score * 100).toFixed(0)}%`, pct: analysis.quality.quality_score * 100, good: !analysis.abstain },
                { label: "Motion Blur", val: `${(analysis.quality.blur_score * 100).toFixed(0)}% (Lap=${analysis.quality.laplacian_variance.toFixed(0)})`, pct: analysis.quality.blur_score * 100, good: analysis.quality.blur_score < 0.5 },
                { label: "FFT Streak", val: `${(analysis.quality.fft_streak_score * 100).toFixed(0)}%`, pct: analysis.quality.fft_streak_score * 100, good: analysis.quality.fft_streak_score < 0.6 },
                { label: "Spray / Occlusion", val: `${(analysis.quality.occlusion_spray_score * 100).toFixed(0)}%`, pct: analysis.quality.occlusion_spray_score * 100, good: analysis.quality.occlusion_spray_score < 0.6 },
              ].map((g) => (
                <div key={g.label} className="rounded-lg bg-obsidian p-2.5">
                  <div className="flex justify-between text-[10px] uppercase text-gray-400">
                    <span>{g.label}</span>
                  </div>
                  <div className="mt-0.5 font-bold text-white">{g.val}</div>
                  <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-carbon-light">
                    <div
                      style={{ width: `${Math.min(100, Math.max(4, g.pct))}%` }}
                      className={`h-full ${g.good ? "bg-emerald-400" : "bg-rose-500"}`}
                    />
                  </div>
                </div>
              ))}
            </div>
          </div>

          <div className="space-y-4 lg:col-span-7">
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
              <KpiCard
                label={`Wing State (${analysis.wing_state.era})`}
                value={analysis.wing_state.state}
                subtext={`Confidence ${(analysis.wing_state.confidence * 100).toFixed(0)}% · Slot ${(analysis.wing_state.slot_gap_ratio * 100).toFixed(0)}%`}
                accent={analysis.abstain ? "red" : "emerald"}
                icon={<Eye className="h-4 w-4" />}
              />
              <KpiCard
                label="Corner Phase (Farnebäck)"
                value={analysis.corner_phase.phase.toUpperCase()}
                subtext={`Conf ${(analysis.corner_phase.confidence * 100).toFixed(0)}% · Exp ${analysis.corner_phase.flow_expansion.toFixed(2)}`}
                accent="blue"
              />
              <KpiCard
                label="Normalized Curvature κ"
                value={
                  analysis.line_curvature.kappa_norm_mean !== null
                    ? `${analysis.line_curvature.kappa_norm_mean.toFixed(3)} ± ${analysis.line_curvature.kappa_norm_std?.toFixed(3)}`
                    : "ABSTAINED"
                }
                subtext={`scale_unknown=true · ${analysis.line_curvature.turn_direction}`}
                accent="amber"
              />
            </div>

            {/* Uncertainty & Failure-Mode Panel */}
            <div className="pit-card p-5">
              <h3 className="text-sm font-bold uppercase tracking-wider text-white">
                Failure-Mode Diagnostics &amp; Uncertainty Band
              </h3>
              <div className="mt-3 flex flex-wrap gap-2">
                {analysis.failure_modes.length === 0 ? (
                  <span className="rounded-full bg-emerald-500/15 px-3 py-1 font-mono text-xs text-emerald-400">
                    NO DEGRADATION FLAGS
                  </span>
                ) : (
                  analysis.failure_modes.map((fm) => (
                    <span
                      key={fm}
                      className="inline-flex items-center gap-1.5 rounded-full border border-rose-500/40 bg-rose-500/15 px-3 py-1 font-mono text-xs font-bold text-rose-300"
                    >
                      <AlertOctagon className="h-3.5 w-3.5" />
                      {fm}
                    </span>
                  ))
                )}
              </div>
              <p className="mt-3 font-mono text-xs text-gray-400">
                Uncalibrated Homography 95% CI:{" "}
                <span className="text-gray-200">
                  {analysis.line_curvature.ci95_low !== null
                    ? `[${analysis.line_curvature.ci95_low.toFixed(3)}, ${analysis.line_curvature.ci95_high?.toFixed(3)}]`
                    : "N/A (Abstained)"}
                </span>{" "}
                · Units: <span className="text-amber-300">{analysis.line_curvature.units}</span>
              </p>
            </div>

            {/* Permanent Unobservable Quantities Card */}
            <div className="rounded-xl border border-amber-500/40 bg-amber-500/5 p-5">
              <div className="flex items-center gap-2 text-sm font-bold uppercase tracking-wider text-amber-300">
                <ShieldAlert className="h-4 w-4" />
                Unobservable Quantities (RGB Onboard Camera Limits)
              </div>
              <p className="mt-1 text-xs text-gray-300">
                Visible-spectrum RGB cameras <strong>cannot</strong> measure internal PU, MGU-K,
                battery, or brake-core temperatures, nor metric distances without camera calibration:
              </p>
              <ul className="mt-3 space-y-2 text-xs">
                {analysis.unobservables.map((u) => (
                  <li key={u.quantity} className="rounded-lg border border-pit-border/80 bg-obsidian/70 p-2.5">
                    <span className="font-semibold text-white">{u.quantity}:</span>{" "}
                    <span className="text-gray-400">{u.reason}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>
        </section>
      )}

      {/* Risk-Coverage Curve & 3-Way Fusion Ablation Table */}
      {evalData && (
        <section className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="pit-card p-5">
            <h3 className="text-sm font-bold uppercase tracking-wider text-white">
              Selective Prediction Risk-Coverage Curve
            </h3>
            <p className="mt-0.5 text-xs text-gray-400">
              Abstaining on low-quality frames reduces error rate by{" "}
              <strong className="text-emerald-400">
                {(evalData.risk_reduction_via_abstention * 100).toFixed(1)}%
              </strong>{" "}
              (Selective Acc: {(evalData.selective_accuracy_accepted * 100).toFixed(1)}% at{" "}
              {(evalData.coverage_at_threshold * 100).toFixed(0)}% coverage)
            </p>
            <div className="mt-4 h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart
                  data={evalData.risk_coverage_curve.map((p) => ({
                    coveragePct: Number((p.coverage * 100).toFixed(0)),
                    riskPct: Number((p.selective_risk * 100).toFixed(1)),
                    accPct: Number((p.selective_accuracy * 100).toFixed(1)),
                  }))}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#22283A" />
                  <XAxis dataKey="coveragePct" stroke="#9CA3AF" unit="%" tick={{ fill: "#9CA3AF", fontSize: 11 }} />
                  <YAxis stroke="#9CA3AF" unit="%" tick={{ fill: "#9CA3AF", fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{ backgroundColor: "#11141D", borderColor: "#262C3D", borderRadius: 10, fontSize: 12 }}
                  />
                  <Line type="monotone" dataKey="riskPct" name="Selective Error (Risk %)" stroke="#E10600" strokeWidth={2.4} />
                  <Line type="monotone" dataKey="accPct" name="Selective Accuracy %" stroke="#22C55E" strokeWidth={2} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="pit-card p-5">
            <h3 className="text-sm font-bold uppercase tracking-wider text-white">
              3-Way Sensor-Fusion Ablation (Under Telemetry Dropout)
            </h3>
            <p className="mt-0.5 text-xs text-gray-400">
              Comparing Image-Only vs. Telemetry-Only vs. Quality-Gated Late Fusion ({evalData.n_samples} frames)
            </p>
            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-pit-border font-mono uppercase text-gray-400">
                    <th className="py-2 pr-3">Tel. Dropout</th>
                    <th className="py-2 pr-3">Image-Only</th>
                    <th className="py-2 pr-3">Telemetry-Only</th>
                    <th className="py-2 pr-3">Late Fusion</th>
                    <th className="py-2">Fusion Gain</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-pit-border/50 font-mono">
                  {evalData.ablation_table.map((row) => (
                    <tr key={row.telemetry_dropout_pct} className="hover:bg-carbon-light/60">
                      <td className="py-3 pr-3 font-bold text-white">{row.telemetry_dropout_pct}%</td>
                      <td className="py-3 pr-3 text-gray-300">{(row.image_only_accuracy * 100).toFixed(1)}%</td>
                      <td className="py-3 pr-3 text-amber-300">{(row.telemetry_only_accuracy * 100).toFixed(1)}%</td>
                      <td className="py-3 pr-3 font-bold text-emerald-400">
                        {(row.late_fusion_accuracy * 100).toFixed(1)}%
                      </td>
                      <td className="py-3 text-sky-300">
                        {row.fusion_gain_over_telemetry >= 0 ? "+" : ""}
                        {(row.fusion_gain_over_telemetry * 100).toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            <div className="mt-4">
              <div className="font-mono text-[10px] uppercase text-gray-400">
                Failure Modes Observed Across Evaluation Set
              </div>
              <div className="mt-2 flex flex-wrap gap-2">
                {Object.entries(evalData.failure_mode_counts).map(([k, v]) => (
                  <span
                    key={k}
                    className="rounded-md border border-pit-border bg-obsidian px-2.5 py-1 font-mono text-[11px] text-gray-300"
                  >
                    {k}: <strong className="text-rose-400">{v}</strong>
                  </span>
                ))}
              </div>
            </div>
          </div>
        </section>
      )}
    </div>
  );
}
