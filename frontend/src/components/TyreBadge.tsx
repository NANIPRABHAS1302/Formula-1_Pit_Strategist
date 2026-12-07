"use client";

import type { Compound } from "@/lib/types";

const COMPOUND_STYLES: Record<
  Compound,
  { ring: string; bg: string; text: string; short: string; label: string }
> = {
  SOFT: {
    ring: "border-[#FF2E2E]",
    bg: "bg-[#FF2E2E]/15",
    text: "text-[#FF5555]",
    short: "S",
    label: "Soft",
  },
  MEDIUM: {
    ring: "border-[#FFD600]",
    bg: "bg-[#FFD600]/15",
    text: "text-[#FFD600]",
    short: "M",
    label: "Medium",
  },
  HARD: {
    ring: "border-[#F3F4F6]",
    bg: "bg-[#F3F4F6]/15",
    text: "text-[#F3F4F6]",
    short: "H",
    label: "Hard",
  },
  INTERMEDIATE: {
    ring: "border-[#22C55E]",
    bg: "bg-[#22C55E]/15",
    text: "text-[#4ADE80]",
    short: "I",
    label: "Inter",
  },
  WET: {
    ring: "border-[#3B82F6]",
    bg: "bg-[#3B82F6]/15",
    text: "text-[#60A5FA]",
    short: "W",
    label: "Wet",
  },
};

export function TyreBadge({
  compound,
  compact = false,
}: {
  compound: Compound | string;
  compact?: boolean;
}) {
  const key = (compound.toUpperCase() as Compound) in COMPOUND_STYLES
    ? (compound.toUpperCase() as Compound)
    : "MEDIUM";
  const s = COMPOUND_STYLES[key];

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border ${s.ring} ${s.bg} px-2 py-0.5 font-mono text-[11px] font-bold uppercase tracking-wide ${s.text}`}
    >
      <span
        className={`flex h-4 w-4 items-center justify-center rounded-full border-2 ${s.ring} bg-obsidian text-[10px] font-black leading-none`}
      >
        {s.short}
      </span>
      {!compact && <span>{s.label}</span>}
    </span>
  );
}

export function getCompoundColor(compound: string): string {
  switch (compound.toUpperCase()) {
    case "SOFT":
      return "#FF2E2E";
    case "MEDIUM":
      return "#FFD600";
    case "HARD":
      return "#E5E7EB";
    case "INTERMEDIATE":
      return "#22C55E";
    case "WET":
      return "#3B82F6";
    default:
      return "#9CA3AF";
  }
}
