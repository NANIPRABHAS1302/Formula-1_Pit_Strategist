"use client";

import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ShapFeatureItem } from "@/lib/types";

const FEATURE_LABELS: Record<string, string> = {
  constructor_pace_offset: "Constructor Pace Offset",
  compound_id: "Tyre Compound",
  stint_number: "Stint Number",
  tyre_age_delta: "Tyre Age vs Cliff",
  tyre_age: "Tyre Age (Laps)",
  tyre_age_sq: "Tyre Age² (Non-Linear)",
  lap_number: "Lap Number",
  gap_ahead: "Gap Ahead / Dirty Air",
  in_dirty_air: "In Dirty Air (<1.2s)",
  street_circuit: "Street Circuit Flag",
  fuel_proxy: "Fuel Load Proxy",
  rainfall: "Rainfall Crossover",
  track_temp: "Track Temperature",
  track_temp_delta: "Track-Air Temp Delta",
  air_temp: "Air Temperature",
  humidity: "Humidity",
  rolling_3race_upgrade_delta: "3-Race Upgrade Delta",
  quali_pace_delta: "Qualifying Pace Delta",
  reg_era_id: "Regulation Era (2018–2026)",
  circuit_base_pace: "Circuit Base Pace",
  is_2026_era: "2026 Reg Era Flag",
};

export function ShapChart({
  features,
  title = "SHAP Feature Importance (Lap-Time Regressor)",
}: {
  features: ShapFeatureItem[];
  title?: string;
}) {
  const chartData = features.slice(0, 10).map((f) => ({
    name: FEATURE_LABELS[f.feature] || f.feature,
    value: Number(f.mean_abs_shap.toFixed(4)),
  }));

  return (
    <div className="pit-card p-5">
      <div className="mb-4">
        <h3 className="text-sm font-bold uppercase tracking-wider text-white">{title}</h3>
        <p className="mt-0.5 text-xs text-gray-400">
          Mean absolute SHAP impact (seconds/lap) computed via TreeExplainer on held-out 2026 laps
        </p>
      </div>
      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart
            data={chartData}
            layout="vertical"
            margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
          >
            <CartesianGrid strokeDasharray="3 3" stroke="#22283A" horizontal={false} />
            <XAxis
              type="number"
              stroke="#9CA3AF"
              tick={{ fill: "#9CA3AF", fontSize: 11 }}
              unit="s"
            />
            <YAxis
              type="category"
              dataKey="name"
              width={150}
              stroke="#9CA3AF"
              tick={{ fill: "#E5E7EB", fontSize: 11 }}
            />
            <Tooltip
              formatter={(v: number) => [`${v.toFixed(4)} s/lap`, "Mean |SHAP|"]}
              contentStyle={{
                backgroundColor: "#11141D",
                borderColor: "#262C3D",
                borderRadius: 10,
                fontSize: 12,
              }}
            />
            <Bar dataKey="value" radius={[0, 6, 6, 0]}>
              {chartData.map((_, idx) => (
                <Cell
                  key={`shap-${idx}`}
                  fill={idx < 3 ? "#E10600" : idx < 6 ? "#F59E0B" : "#38BDF8"}
                />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
