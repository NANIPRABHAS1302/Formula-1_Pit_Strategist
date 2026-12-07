"use client";

import type { StrategyResult } from "@/lib/types";
import { getCompoundColor, TyreBadge } from "./TyreBadge";

function formatRaceTime(sec: number): string {
  const mins = Math.floor(sec / 60);
  const rem = sec - mins * 60;
  return `${mins}:${rem.toFixed(2).padStart(5, "0")}`;
}

export function StintTimeline({
  strategies,
  totalLaps,
  scLap,
}: {
  strategies: StrategyResult[];
  totalLaps: number;
  scLap?: number | null;
}) {
  const bestTime = Math.min(...strategies.map((s) => s.total_time_sec));

  return (
    <div className="pit-card p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-bold uppercase tracking-wider text-white">
            Lap-by-Lap Stint Strategy Timeline
          </h3>
          <p className="text-xs text-gray-400">
            Comparing MaskablePPO (RL), DP Optimal, Fixed 1-Stop, and Fixed 2-Stop over {totalLaps}{" "}
            laps
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <TyreBadge compound="SOFT" compact />
          <TyreBadge compound="MEDIUM" compact />
          <TyreBadge compound="HARD" compact />
          <TyreBadge compound="INTERMEDIATE" compact />
        </div>
      </div>

      <div className="space-y-4">
        {strategies.map((strat) => {
          const delta = strat.total_time_sec - bestTime;
          const isBest = Math.abs(delta) < 0.01;
          return (
            <div key={strat.strategy_name} className="space-y-1.5">
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                <div className="flex items-center gap-2">
                  <span className="font-semibold text-white">{strat.strategy_name}</span>
                  {isBest && (
                    <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 font-mono text-[10px] font-bold uppercase text-emerald-400">
                      Fastest
                    </span>
                  )}
                  <span className="font-mono text-[11px] text-gray-400">
                    {strat.stops_made} stop{strat.stops_made === 1 ? "" : "s"}
                    {strat.pit_laps.length > 0 ? ` (L${strat.pit_laps.join(", L")})` : ""}
                  </span>
                </div>
                <div className="flex items-center gap-3 font-mono tabular-nums">
                  <span className="text-gray-300">{formatRaceTime(strat.total_time_sec)}</span>
                  <span
                    className={
                      isBest ? "font-bold text-emerald-400" : "text-amber-300"
                    }
                  >
                    {isBest ? "REF" : `+${delta.toFixed(2)}s`}
                  </span>
                  <span className="rounded bg-carbon-light px-1.5 py-0.5 text-[11px] text-gray-200">
                    P{strat.expected_finish_position}
                  </span>
                </div>
              </div>

              <div className="relative flex h-8 w-full overflow-hidden rounded-lg border border-pit-border bg-obsidian">
                {strat.stints.map((stint, idx) => {
                  const len = Math.max(1, stint.end_lap - stint.start_lap + 1);
                  const widthPct = (len / Math.max(1, totalLaps)) * 100;
                  const bg = getCompoundColor(stint.compound);
                  const darkText =
                    stint.compound === "MEDIUM" || stint.compound === "HARD";
                  return (
                    <div
                      key={`${stint.compound}-${idx}-${stint.start_lap}`}
                      style={{ width: `${widthPct}%`, backgroundColor: bg }}
                      className={`flex h-full items-center justify-center border-r border-obsidian/80 px-1 font-mono text-[11px] font-extrabold transition-all ${
                        darkText ? "text-obsidian" : "text-white"
                      }`}
                      title={`${stint.compound}: Laps ${stint.start_lap}-${stint.end_lap} (${len} laps)`}
                    >
                      {widthPct > 11 ? `${stint.compound[0]} · ${len}L` : stint.compound[0]}
                    </div>
                  );
                })}

                {scLap && scLap > 1 && scLap < totalLaps && (
                  <div
                    style={{ left: `${(scLap / totalLaps) * 100}%` }}
                    className="pointer-events-none absolute bottom-0 top-0 w-0.5 bg-amber-400 shadow-[0_0_8px_#F59E0B]"
                    title={`Safety Car deployed on Lap ${scLap}`}
                  />
                )}
              </div>
            </div>
          );
        })}
      </div>

      <div className="mt-3 flex justify-between font-mono text-[10px] text-gray-500">
        <span>LAP 1</span>
        <span>LAP {Math.round(totalLaps * 0.25)}</span>
        <span>LAP {Math.round(totalLaps * 0.5)}</span>
        <span>LAP {Math.round(totalLaps * 0.75)}</span>
        <span>LAP {totalLaps}</span>
      </div>
    </div>
  );
}
