"use client";

import type { ReactNode } from "react";

interface KpiCardProps {
  label: string;
  value: string;
  subtext?: string;
  accent?: "red" | "emerald" | "amber" | "blue" | "neutral";
  icon?: ReactNode;
}

const ACCENT_MAP = {
  red: "border-t-f1-red text-f1-red",
  emerald: "border-t-emerald-400 text-emerald-400",
  amber: "border-t-amber-400 text-amber-400",
  blue: "border-t-sky-400 text-sky-400",
  neutral: "border-t-pit-border text-gray-300",
};

export function KpiCard({
  label,
  value,
  subtext,
  accent = "neutral",
  icon,
}: KpiCardProps) {
  const accentCls = ACCENT_MAP[accent];
  return (
    <div className={`pit-card border-t-2 p-4 ${accentCls.split(" ")[0]}`}>
      <div className="flex items-center justify-between gap-2">
        <span className="text-[11px] font-semibold uppercase tracking-wider text-gray-400">
          {label}
        </span>
        {icon && <span className={accentCls.split(" ")[1]}>{icon}</span>}
      </div>
      <div className="mt-2 font-mono text-2xl font-bold tracking-tight text-white tabular-nums">
        {value}
      </div>
      {subtext && <p className="mt-1 text-xs text-gray-400">{subtext}</p>}
    </div>
  );
}
