"use client";

import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

export interface ChartSeries {
  key: string;
  label: string;
  color: string;
  dashed?: boolean;
}

export function DegradationChart({
  title,
  subtitle,
  data,
  xKey,
  xLabel,
  yLabel,
  series,
  pitMarkers = [],
  scLap,
}: {
  title: string;
  subtitle?: string;
  data: Record<string, number | string>[];
  xKey: string;
  xLabel: string;
  yLabel: string;
  series: ChartSeries[];
  pitMarkers?: number[];
  scLap?: number | null;
}) {
  return (
    <div className="pit-card p-5">
      <div className="mb-4">
        <h3 className="text-sm font-bold uppercase tracking-wider text-white">{title}</h3>
        {subtitle && <p className="mt-0.5 text-xs text-gray-400">{subtitle}</p>}
      </div>
      <div className="h-72 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 8, right: 16, left: 4, bottom: 16 }}>
            <CartesianGrid strokeDasharray="3 3" stroke="#22283A" />
            <XAxis
              dataKey={xKey}
              stroke="#9CA3AF"
              tick={{ fill: "#9CA3AF", fontSize: 11 }}
              label={{
                value: xLabel,
                position: "insideBottom",
                offset: -8,
                fill: "#9CA3AF",
                fontSize: 11,
              }}
            />
            <YAxis
              stroke="#9CA3AF"
              tick={{ fill: "#9CA3AF", fontSize: 11 }}
              domain={["auto", "auto"]}
              label={{
                value: yLabel,
                angle: -90,
                position: "insideLeft",
                fill: "#9CA3AF",
                fontSize: 11,
              }}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "#11141D",
                borderColor: "#262C3D",
                borderRadius: 10,
                fontSize: 12,
              }}
              labelStyle={{ color: "#F3F4F6", fontWeight: 700 }}
            />
            <Legend wrapperStyle={{ fontSize: 12, paddingTop: 6 }} />
            {pitMarkers.map((lap) => (
              <ReferenceLine
                key={`pit-${lap}`}
                x={lap}
                stroke="#E10600"
                strokeDasharray="4 4"
                label={{ value: `PIT L${lap}`, fill: "#FF5555", fontSize: 10, position: "top" }}
              />
            ))}
            {scLap && (
              <ReferenceLine
                x={scLap}
                stroke="#F59E0B"
                strokeWidth={2}
                label={{ value: `SC L${scLap}`, fill: "#FBBF24", fontSize: 10, position: "top" }}
              />
            )}
            {series.map((s) => (
              <Line
                key={s.key}
                type="monotone"
                dataKey={s.key}
                name={s.label}
                stroke={s.color}
                strokeWidth={2.2}
                strokeDasharray={s.dashed ? "5 4" : undefined}
                dot={false}
                activeDot={{ r: 4 }}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
