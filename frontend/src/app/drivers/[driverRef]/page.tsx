"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  ArrowLeft,
  ArrowRight,
  Award,
  Calendar,
  CheckCircle2,
  Compass,
  Crown,
  ExternalLink,
  Flag,
  Gauge,
  MapPin,
  ShieldCheck,
  Sparkles,
  Target,
  TrendingUp,
  Trophy,
  Zap,
} from "lucide-react";
import {
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
} from "recharts";
import { DriverHelmetSvg } from "@/components/DriverHelmetSvg";
import { api } from "@/lib/api";
import type { CareerMilestone, CareerMilestoneCategory, DriverDossierResponse } from "@/lib/types";

type TimelineFilter = "all" | "championship" | "podiums" | "chapters";

const MILESTONE_STYLE: Record<
  CareerMilestoneCategory,
  { badge: string; dot: string; label: string }
> = {
  debut: {
    badge: "border-sky-500/40 bg-sky-500/10 text-sky-300",
    dot: "bg-sky-400 ring-sky-400/30",
    label: "Debut",
  },
  first_podium: {
    badge: "border-emerald-500/40 bg-emerald-500/10 text-emerald-300",
    dot: "bg-emerald-400 ring-emerald-400/30",
    label: "Maiden Podium",
  },
  first_win: {
    badge: "border-f1-red/50 bg-f1-red/15 text-red-300",
    dot: "bg-f1-red ring-f1-red/35",
    label: "First Victory",
  },
  transfer: {
    badge: "border-purple-400/40 bg-purple-500/10 text-purple-300",
    dot: "bg-purple-400 ring-purple-400/30",
    label: "Team Transfer",
  },
  championship: {
    badge: "border-champ-gold/60 bg-champ-gold/15 text-champ-gold",
    dot: "bg-champ-gold ring-champ-gold/40",
    label: "World Title",
  },
  milestone: {
    badge: "border-amber-400/40 bg-amber-500/10 text-amber-300",
    dot: "bg-amber-400 ring-amber-400/30",
    label: "Milestone",
  },
  final_race: {
    badge: "border-pit-border bg-[#0B0D10] text-gray-300",
    dot: "bg-gray-400 ring-gray-400/25",
    label: "Latest / Final",
  },
};

export default function DriverDossierPage() {
  const params = useParams<{ driverRef: string }>();
  const driverRef = typeof params?.driverRef === "string" ? params.driverRef : "";

  const [dossier, setDossier] = useState<DriverDossierResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [timelineFilter, setTimelineFilter] = useState<TimelineFilter>("all");

  useEffect(() => {
    if (!driverRef) return;
    let active = true;
    setLoading(true);
    setError(null);
    api
      .driverDossier(driverRef)
      .then((res) => {
        if (!active) return;
        setDossier(res);
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Unable to load driver dossier");
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [driverRef]);

  const filteredTimeline = useMemo<CareerMilestone[]>(() => {
    if (!dossier) return [];
    const all = dossier.career_timeline;
    if (timelineFilter === "all") return all;
    if (timelineFilter === "championship") {
      return all.filter((m) => m.category === "championship");
    }
    if (timelineFilter === "podiums") {
      return all.filter((m) => m.category === "first_podium" || m.category === "first_win");
    }
    return all.filter(
      (m) => m.category === "debut" || m.category === "transfer" || m.category === "final_race"
    );
  }, [dossier, timelineFilter]);

  if (loading) {
    return (
      <div className="space-y-6">
        <div className="h-6 w-40 animate-pulse rounded bg-pit-border/60" />
        <div className="h-72 animate-pulse rounded-2xl border border-pit-border bg-[#151921]" />
        <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
          {Array.from({ length: 6 }).map((_, i) => (
            <div key={i} className="h-28 animate-pulse rounded-xl border border-pit-border bg-[#151921]" />
          ))}
        </div>
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="h-96 animate-pulse rounded-2xl border border-pit-border bg-[#151921] lg:col-span-6" />
          <div className="h-96 animate-pulse rounded-2xl border border-pit-border bg-[#151921] lg:col-span-6" />
        </div>
      </div>
    );
  }

  if (error || !dossier) {
    return (
      <div className="space-y-5">
        <Link
          href="/drivers"
          className="inline-flex items-center gap-2 font-mono text-xs font-semibold uppercase tracking-wider text-gray-400 transition hover:text-white"
        >
          <ArrowLeft className="h-4 w-4" />
          Back to Driver Archive
        </Link>
        <div className="rounded-2xl border border-f1-red/40 bg-[#151921] p-8 text-center">
          <Flag className="mx-auto h-10 w-10 text-f1-red" />
          <h1 className="mt-3 text-xl font-bold text-white">Driver Dossier Not Found</h1>
          <p className="mt-1 text-sm text-gray-400">
            {error || `No historical telemetry dossier exists for "${driverRef}".`}
          </p>
          <Link href="/drivers" className="pit-btn-primary mt-5 inline-flex">
            Browse 1950–2026 Archive
          </Link>
        </div>
      </div>
    );
  }

  const isChampion = dossier.championships > 0;
  const watermark =
    dossier.display_number != null ? String(dossier.display_number) : dossier.code || "F1";
  const winRatePct = ((dossier.wins / Math.max(dossier.total_starts, 1)) * 100).toFixed(1);
  const podiumRatePct = ((dossier.podiums / Math.max(dossier.total_starts, 1)) * 100).toFixed(1);
  const poleRatePct = ((dossier.pole_positions / Math.max(dossier.total_starts, 1)) * 100).toFixed(1);
  const gainStr =
    dossier.avg_grid_to_finish_gain >= 0
      ? `+${dossier.avg_grid_to_finish_gain.toFixed(2)}`
      : dossier.avg_grid_to_finish_gain.toFixed(2);

  const radarData = dossier.strength_index.axes.map((pt) => ({
    axis: pt.axis === "Longevity & Adaptability" ? "Longevity" : pt.axis,
    fullAxis: pt.axis,
    score: pt.score,
    fieldAvg: pt.field_avg,
  }));

  return (
    <div className="space-y-6">
      {/* Top Breadcrumb Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <Link
          href="/drivers"
          className="inline-flex items-center gap-2 rounded-lg border border-pit-border bg-[#151921] px-3 py-1.5 font-mono text-xs font-semibold uppercase tracking-wider text-gray-300 transition hover:border-f1-red hover:text-white"
        >
          <ArrowLeft className="h-3.5 w-3.5" />
          Driver Archive
        </Link>
        <div className="flex items-center gap-2 font-mono text-[11px] uppercase tracking-wider text-gray-400">
          <span>REF: {dossier.driver_ref}</span>
          <span className="text-pit-border">•</span>
          <span>{dossier.decades.join(" / ")}</span>
          {dossier.url && (
            <>
              <span className="text-pit-border">•</span>
              <a
                href={dossier.url}
                target="_blank"
                rel="noreferrer"
                className="inline-flex items-center gap-1 text-gray-300 transition hover:text-white"
              >
                Wiki <ExternalLink className="h-3 w-3" />
              </a>
            </>
          )}
        </div>
      </div>

      {/* 1. SPLIT-SCREEN EDITORIAL HERO */}
      <section
        className={`relative overflow-hidden rounded-2xl border bg-[#0A0A0C] ${
          isChampion ? "border-champ-gold/45" : "border-pit-border"
        }`}
      >
        {/* Top Livery Racing Stripe */}
        <div
          className="h-1.5 w-full"
          style={{
            background: isChampion
              ? `linear-gradient(90deg, ${dossier.primary_color} 0%, #D4AF37 65%, ${dossier.primary_color} 100%)`
              : `linear-gradient(90deg, ${dossier.primary_color} 0%, #E10600 100%)`,
          }}
        />

        {/* Ambient constructor glow */}
        <div
          className="pointer-events-none absolute -right-16 -top-16 h-80 w-80 rounded-full opacity-20 blur-3xl"
          style={{
            background: `radial-gradient(circle, ${dossier.primary_color} 0%, transparent 70%)`,
          }}
        />

        {/* Giant Translucent Racing Number Watermark */}
        <div
          className={`pointer-events-none select-none absolute -bottom-8 right-4 font-mono text-[150px] font-black italic leading-none tracking-tighter sm:text-[210px] ${
            isChampion ? "text-champ-gold/[0.07]" : "text-white/[0.05]"
          }`}
        >
          {watermark}
        </div>

        <div className="relative grid grid-cols-1 gap-8 p-6 sm:p-8 lg:grid-cols-12 lg:items-center">
          {/* Left Identity Column */}
          <div className="space-y-4 lg:col-span-7">
            <div className="flex flex-wrap items-center gap-2">
              <span
                className="inline-flex items-center gap-1.5 rounded-full border px-3 py-1 font-mono text-[11px] font-bold uppercase tracking-wider text-white"
                style={{
                  borderColor: `${dossier.primary_color}88`,
                  backgroundColor: `${dossier.primary_color}22`,
                }}
              >
                <span
                  className="h-2 w-2 rounded-full"
                  style={{ backgroundColor: dossier.primary_color }}
                />
                {dossier.primary_constructor}
              </span>

              {dossier.code && (
                <span className="rounded-full border border-pit-border bg-[#151921] px-2.5 py-1 font-mono text-[11px] font-bold tracking-widest text-gray-200">
                  {dossier.code}
                </span>
              )}

              {isChampion && (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-champ-gold/60 bg-champ-gold/15 px-3 py-1 font-mono text-[11px] font-bold uppercase tracking-wider text-champ-gold shadow-[0_0_20px_rgba(212,175,55,0.2)]">
                  <Crown className="h-3.5 w-3.5" />
                  {dossier.championships}× World Champion
                </span>
              )}
            </div>

            <div>
              <p className="text-sm font-semibold uppercase tracking-[0.26em] text-gray-400 sm:text-base">
                {dossier.forename}
              </p>
              <h1 className="mt-0.5 text-4xl font-black uppercase leading-none tracking-tight text-white sm:text-6xl">
                {dossier.surname}
              </h1>
              <p className="mt-2 font-mono text-xs uppercase tracking-widest text-f1-red">
                {dossier.tactical_profile.archetype}
              </p>
            </div>

            {/* Metadata pills */}
            <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-sm text-gray-300">
              <span className="inline-flex items-center gap-1.5">
                <MapPin className="h-4 w-4 text-gray-500" />
                {dossier.nationality}
              </span>
              <span className="inline-flex items-center gap-1.5 font-mono">
                <Calendar className="h-4 w-4 text-gray-500" />
                {dossier.active_years} ({dossier.seasons_active}{" "}
                {dossier.seasons_active === 1 ? "season" : "seasons"})
              </span>
              {dossier.dob && (
                <span className="inline-flex items-center gap-1.5 font-mono text-xs text-gray-400">
                  Born {dossier.dob}
                </span>
              )}
            </div>

            {/* World Champion Gold Laurels Strip */}
            {isChampion && (
              <div className="rounded-xl border border-champ-gold/35 bg-gradient-to-r from-champ-gold/15 via-champ-gold/5 to-transparent p-3.5">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1.5 font-mono text-[11px] font-bold uppercase tracking-wider text-champ-gold">
                    <Trophy className="h-3.5 w-3.5" />
                    Championship Laurels
                  </span>
                  <div className="flex flex-wrap gap-1.5">
                    {dossier.championship_years.map((yr) => (
                      <span
                        key={yr}
                        className="rounded border border-champ-gold/50 bg-[#0A0A0C]/90 px-2 py-0.5 font-mono text-xs font-bold text-champ-gold tabular-nums"
                      >
                        ★ {yr}
                      </span>
                    ))}
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Right Split Visual — Custom SVG Helmet & Overall Index Badge */}
          <div className="flex flex-col items-center justify-center rounded-2xl border border-pit-border/80 bg-[#151921]/85 p-6 backdrop-blur-md lg:col-span-5">
            <div className="flex w-full items-center justify-between font-mono text-[10px] uppercase tracking-widest text-gray-400">
              <span>Primary Livery Helmet</span>
              <span className="text-gray-300">
                {dossier.permanent_number != null
                  ? `Permanent #${dossier.permanent_number}`
                  : dossier.display_number != null
                  ? `Iconic #${dossier.display_number}`
                  : dossier.code || "Archive"}
              </span>
            </div>

            <DriverHelmetSvg
              primaryColor={dossier.primary_color}
              isChampion={isChampion}
              code={dossier.code}
              number={dossier.display_number}
              className="my-2 h-40 w-52 sm:h-44 sm:w-56 drop-shadow-[0_14px_24px_rgba(0,0,0,0.65)]"
            />

            <div className="mt-2 grid w-full grid-cols-3 gap-2 border-t border-pit-border/80 pt-3 text-center">
              <div>
                <div className="font-mono text-[10px] uppercase text-gray-400">Strength Idx</div>
                <div
                  className={`mt-0.5 font-mono text-lg font-black tabular-nums ${
                    isChampion ? "text-champ-gold" : "text-white"
                  }`}
                >
                  {dossier.strength_index.overall_index.toFixed(1)}
                </div>
              </div>
              <div>
                <div className="font-mono text-[10px] uppercase text-gray-400">Avg Quali</div>
                <div className="mt-0.5 font-mono text-lg font-bold text-white tabular-nums">
                  {dossier.avg_qualifying_pos != null ? `P${dossier.avg_qualifying_pos.toFixed(1)}` : "—"}
                </div>
              </div>
              <div>
                <div className="font-mono text-[10px] uppercase text-gray-400">Avg Finish</div>
                <div className="mt-0.5 font-mono text-lg font-bold text-white tabular-nums">
                  {dossier.avg_finish_pos != null ? `P${dossier.avg_finish_pos.toFixed(1)}` : "—"}
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* 2. TELEMETRY KPI BENTO BAR */}
      <section className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
        <TelemetryBentoCard
          label="Championships"
          value={String(dossier.championships)}
          subtext={
            isChampion
              ? `${dossier.championship_years[0]}–${dossier.championship_years[dossier.championship_years.length - 1]}`
              : "Non-title campaign"
          }
          accent={isChampion ? "gold" : "neutral"}
          icon={<Crown className="h-4 w-4" />}
        />
        <TelemetryBentoCard
          label="Grand Prix Wins"
          value={String(dossier.wins)}
          subtext={`${winRatePct}% win rate`}
          accent={dossier.wins > 0 ? "red" : "neutral"}
          icon={<Trophy className="h-4 w-4" />}
        />
        <TelemetryBentoCard
          label="Podiums"
          value={String(dossier.podiums)}
          subtext={`${podiumRatePct}% podium rate`}
          accent="neutral"
          icon={<Award className="h-4 w-4" />}
        />
        <TelemetryBentoCard
          label="Pole Positions"
          value={String(dossier.pole_positions)}
          subtext={`${poleRatePct}% · ${dossier.fastest_laps} FL`}
          accent="neutral"
          icon={<Zap className="h-4 w-4" />}
        />
        <TelemetryBentoCard
          label="Total Starts"
          value={String(dossier.total_starts)}
          subtext={`${dossier.total_points.toLocaleString()} career pts`}
          accent="neutral"
          icon={<Flag className="h-4 w-4" />}
        />
        <TelemetryBentoCard
          label="Avg Grid→Finish"
          value={gainStr}
          subtext={
            dossier.avg_grid_to_finish_gain >= 0
              ? "Avg places gained"
              : "Front-row defense delta"
          }
          accent={dossier.avg_grid_to_finish_gain >= 0.4 ? "emerald" : "neutral"}
          icon={<TrendingUp className="h-4 w-4" />}
        />
      </section>

      {/* 3. DRIVER STRENGTH INDEX (5-AXIS RADAR) + TACTICAL & STRATEGY BREAKDOWN */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* 5-Axis Recharts RadarChart */}
        <div className="rounded-2xl border border-pit-border bg-[#151921] p-5 sm:p-6 lg:col-span-6">
          <div className="flex flex-wrap items-start justify-between gap-2">
            <div>
              <div className="flex items-center gap-2 font-mono text-[11px] font-semibold uppercase tracking-widest text-f1-red">
                <Gauge className="h-3.5 w-3.5" />
                5-Axis Driver Strength Index
              </div>
              <h2 className="mt-1 text-lg font-extrabold uppercase tracking-tight text-white">
                Normalized Performance Envelope (0–100)
              </h2>
            </div>
            <div className="rounded-lg border border-pit-border bg-[#0B0D10] px-3 py-1.5 text-right">
              <div className="font-mono text-[9px] uppercase text-gray-400">Composite</div>
              <div
                className={`font-mono text-lg font-black tabular-nums ${
                  isChampion ? "text-champ-gold" : "text-f1-red"
                }`}
              >
                {dossier.strength_index.overall_index.toFixed(1)}
              </div>
            </div>
          </div>

          <div className="mt-4 h-[310px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <RadarChart cx="50%" cy="50%" outerRadius="74%" data={radarData}>
                <PolarGrid stroke="#262C3D" strokeDasharray="3 3" />
                <PolarAngleAxis
                  dataKey="axis"
                  tick={{ fill: "#D1D5DB", fontSize: 11, fontFamily: "var(--font-jetbrains), monospace" }}
                />
                <PolarRadiusAxis
                  angle={90}
                  domain={[0, 100]}
                  tickCount={5}
                  tick={{ fill: "#6B7280", fontSize: 10 }}
                  axisLine={false}
                />
                <Radar
                  name="F1 Historical Field Avg"
                  dataKey="fieldAvg"
                  stroke="#64748B"
                  fill="#64748B"
                  fillOpacity={0.14}
                  strokeDasharray="4 4"
                />
                <Radar
                  name={dossier.full_name}
                  dataKey="score"
                  stroke={isChampion ? "#D4AF37" : "#E10600"}
                  strokeWidth={2.5}
                  fill={isChampion ? "#D4AF37" : "#E10600"}
                  fillOpacity={0.28}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "#0B0D10",
                    borderColor: "#262C3D",
                    borderRadius: "0.75rem",
                    fontSize: "12px",
                    fontFamily: "var(--font-jetbrains), monospace",
                  }}
                  labelFormatter={(_, payload) =>
                    (payload?.[0]?.payload?.fullAxis as string) || ""
                  }
                  formatter={(value: number, name: string) => [`${Number(value).toFixed(1)} / 100`, name]}
                />
              </RadarChart>
            </ResponsiveContainer>
          </div>

          {/* 5-Axis Numeric Telemetry Bars */}
          <div className="mt-2 space-y-2.5 border-t border-pit-border/80 pt-4">
            {dossier.strength_index.axes.map((item) => (
              <div key={item.axis} className="space-y-1">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-medium text-gray-300">{item.axis}</span>
                  <div className="flex items-center gap-3 font-mono tabular-nums">
                    <span className="text-[10px] text-gray-500">
                      Field {item.field_avg.toFixed(1)}
                    </span>
                    <span className="font-bold text-white">{item.score.toFixed(1)}</span>
                  </div>
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#0B0D10]">
                  <div
                    className="h-full rounded-full transition-all duration-500"
                    style={{
                      width: `${Math.min(100, Math.max(4, item.score))}%`,
                      backgroundColor: isChampion ? "#D4AF37" : "#E10600",
                    }}
                  />
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Tactical & Strategy Breakdown */}
        <div className="flex flex-col justify-between gap-4 rounded-2xl border border-pit-border bg-[#151921] p-5 sm:p-6 lg:col-span-6">
          <div className="space-y-4">
            <div>
              <div className="flex items-center gap-2 font-mono text-[11px] font-semibold uppercase tracking-widest text-champ-gold">
                <Target className="h-3.5 w-3.5" />
                Tactical &amp; Strategy Profile
              </div>
              <h2 className="mt-1 text-lg font-extrabold uppercase tracking-tight text-white">
                {dossier.tactical_profile.archetype}
              </h2>
            </div>

            {/* Data-Driven Summary Tags */}
            <div className="flex flex-wrap gap-2">
              {dossier.tactical_profile.tags.map((tag, idx) => (
                <span
                  key={tag}
                  className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 font-mono text-[11px] font-bold uppercase tracking-wider ${
                    idx === 0 && isChampion
                      ? "border-champ-gold/60 bg-champ-gold/15 text-champ-gold"
                      : idx === 0
                      ? "border-f1-red/50 bg-f1-red/15 text-red-200"
                      : "border-pit-border bg-[#0B0D10] text-gray-200"
                  }`}
                >
                  <Sparkles className="h-3 w-3" />
                  {tag}
                </span>
              ))}
            </div>

            {/* Editorial Scouting Prose */}
            <p className="rounded-xl border border-pit-border/80 bg-[#0B0D10]/90 p-4 text-sm leading-relaxed text-gray-300">
              {dossier.tactical_profile.summary}
            </p>

            {/* Qualifying vs Race Delta Box */}
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div className="rounded-xl border border-pit-border/80 bg-[#0B0D10] p-3.5">
                <div className="font-mono text-[10px] uppercase text-gray-400">
                  Quali → Race Delta
                </div>
                <div
                  className={`mt-1 font-mono text-xl font-black tabular-nums ${
                    dossier.tactical_profile.quali_vs_race_delta >= 0
                      ? "text-emerald-400"
                      : "text-amber-400"
                  }`}
                >
                  {dossier.tactical_profile.quali_vs_race_delta >= 0
                    ? `+${dossier.tactical_profile.quali_vs_race_delta.toFixed(2)}`
                    : dossier.tactical_profile.quali_vs_race_delta.toFixed(2)}
                </div>
                <div className="mt-0.5 text-[11px] text-gray-500">
                  Avg Q {dossier.avg_qualifying_pos?.toFixed(1) ?? "—"} → F{" "}
                  {dossier.avg_finish_pos?.toFixed(1) ?? "—"}
                </div>
              </div>

              <div className="rounded-xl border border-pit-border/80 bg-[#0B0D10] p-3.5">
                <div className="font-mono text-[10px] uppercase text-gray-400">
                  Non-Mech Finish
                </div>
                <div className="mt-1 font-mono text-xl font-black text-white tabular-nums">
                  {dossier.non_mech_finish_rate_pct.toFixed(1)}%
                </div>
                <div className="mt-0.5 text-[11px] text-gray-500">
                  Raw finish {dossier.finish_rate_pct.toFixed(1)}%
                </div>
              </div>

              <div className="rounded-xl border border-pit-border/80 bg-[#0B0D10] p-3.5">
                <div className="font-mono text-[10px] uppercase text-gray-400">
                  Constructors
                </div>
                <div className="mt-1 font-mono text-xl font-black text-white tabular-nums">
                  {dossier.constructors_driven.length}
                </div>
                <div className="mt-0.5 text-[11px] text-gray-500">
                  {dossier.seasons_active} active seasons
                </div>
              </div>
            </div>

            {/* Career Signature Traits */}
            <div className="space-y-2">
              <h3 className="flex items-center gap-1.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-gray-400">
                <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                Career Signature Traits
              </h3>
              <ul className="space-y-1.5">
                {dossier.tactical_profile.strengths.map((item) => (
                  <li
                    key={item}
                    className="flex items-start gap-2 rounded-lg border border-pit-border/60 bg-[#0B0D10]/70 px-3 py-2 text-xs text-gray-200"
                  >
                    <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-f1-red" />
                    <span>{item}</span>
                  </li>
                ))}
              </ul>
            </div>
          </div>

          {/* Pit-Wall Strategic Implications */}
          <div className="space-y-2 border-t border-pit-border/80 pt-4">
            <h3 className="flex items-center gap-1.5 font-mono text-[11px] font-semibold uppercase tracking-wider text-gray-400">
              <ShieldCheck className="h-3.5 w-3.5 text-champ-gold" />
              Pit-Wall Strategic Implications
            </h3>
            <div className="space-y-2">
              {dossier.tactical_profile.strategy_notes.map((note) => (
                <p
                  key={note}
                  className="rounded-lg border border-champ-gold/20 bg-champ-gold/[0.04] px-3 py-2 text-xs leading-relaxed text-gray-300"
                >
                  {note}
                </p>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* 4. CONSTRUCTOR LINEAGE (HORIZONTAL SCROLLABLE BADGE TIMELINE) */}
      <section className="rounded-2xl border border-pit-border bg-[#151921] p-5 sm:p-6">
        <div className="flex flex-wrap items-end justify-between gap-2">
          <div>
            <div className="flex items-center gap-2 font-mono text-[11px] font-semibold uppercase tracking-widest text-f1-red">
              <Compass className="h-3.5 w-3.5" />
              Constructor Lineage
            </div>
            <h2 className="mt-1 text-lg font-extrabold uppercase tracking-tight text-white">
              Chronological Team Chapters ({dossier.constructor_lineage.length})
            </h2>
          </div>
          <span className="font-mono text-[11px] text-gray-400">
            Scroll horizontally to inspect each chassis chapter →
          </span>
        </div>

        <div className="mt-5 flex items-stretch gap-3 overflow-x-auto pb-2">
          {dossier.constructor_lineage.map((stint, idx) => (
            <div key={`${stint.constructor_ref}-${stint.start_year}-${idx}`} className="flex items-center gap-3">
              <div
                className={`relative flex min-w-[225px] flex-col justify-between overflow-hidden rounded-xl border bg-[#0B0D10] p-4 transition hover:border-gray-500 ${
                  stint.championships > 0 ? "border-champ-gold/50" : "border-pit-border"
                }`}
              >
                <div
                  className="absolute inset-x-0 top-0 h-1"
                  style={{ backgroundColor: stint.color }}
                />
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs font-bold text-gray-300 tabular-nums">
                      {stint.years_label}
                    </span>
                    {stint.championships > 0 && (
                      <span className="inline-flex items-center gap-1 rounded-full border border-champ-gold/50 bg-champ-gold/15 px-2 py-0.5 font-mono text-[10px] font-bold text-champ-gold">
                        <Crown className="h-2.5 w-2.5" />
                        {stint.championships}× WDC
                      </span>
                    )}
                  </div>
                  <div className="mt-2 flex items-center gap-2">
                    <span
                      className="h-3 w-3 shrink-0 rounded-sm"
                      style={{ backgroundColor: stint.color }}
                    />
                    <h3 className="text-base font-extrabold uppercase tracking-tight text-white">
                      {stint.constructor_name}
                    </h3>
                  </div>
                </div>

                <div className="mt-4 grid grid-cols-3 gap-2 border-t border-pit-border/70 pt-3 font-mono">
                  <div>
                    <div className="text-[9px] uppercase text-gray-500">Starts</div>
                    <div className="text-sm font-bold text-gray-200 tabular-nums">
                      {stint.starts}
                    </div>
                  </div>
                  <div>
                    <div className="text-[9px] uppercase text-gray-500">Wins</div>
                    <div
                      className={`text-sm font-bold tabular-nums ${
                        stint.wins > 0 ? "text-white" : "text-gray-500"
                      }`}
                    >
                      {stint.wins}
                    </div>
                  </div>
                  <div>
                    <div className="text-[9px] uppercase text-gray-500">Pods</div>
                    <div className="text-sm font-bold text-gray-200 tabular-nums">
                      {stint.podiums}
                    </div>
                  </div>
                </div>
              </div>

              {idx < dossier.constructor_lineage.length - 1 && (
                <ArrowRight className="h-4 w-4 shrink-0 text-pit-border" />
              )}
            </div>
          ))}
        </div>
      </section>

      {/* 5. INTERACTIVE VERTICAL CAREER TIMELINE */}
      <section className="rounded-2xl border border-pit-border bg-[#151921] p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <div className="flex items-center gap-2 font-mono text-[11px] font-semibold uppercase tracking-widest text-f1-red">
              <Activity className="h-3.5 w-3.5" />
              Interactive Career Timeline
            </div>
            <h2 className="mt-1 text-lg font-extrabold uppercase tracking-tight text-white">
              Chronological Grand Prix Milestones
            </h2>
          </div>

          {/* Interactive Timeline Category Filters */}
          <div className="flex flex-wrap gap-1.5">
            {(
              [
                { key: "all", label: `All (${dossier.career_timeline.length})` },
                { key: "championship", label: `Titles (${dossier.championships})` },
                { key: "podiums", label: "First Podium & Win" },
                { key: "chapters", label: "Debut & Transfers" },
              ] as { key: TimelineFilter; label: string }[]
            ).map((btn) => (
              <button
                key={btn.key}
                type="button"
                onClick={() => setTimelineFilter(btn.key)}
                className={`rounded-lg border px-3 py-1 font-mono text-[11px] font-semibold transition ${
                  timelineFilter === btn.key
                    ? btn.key === "championship"
                      ? "border-champ-gold bg-champ-gold/15 text-champ-gold"
                      : "border-f1-red bg-f1-red text-white"
                    : "border-pit-border bg-[#0B0D10] text-gray-400 hover:text-white"
                }`}
              >
                {btn.label}
              </button>
            ))}
          </div>
        </div>

        {filteredTimeline.length === 0 ? (
          <div className="mt-5 rounded-xl border border-pit-border/70 bg-[#0B0D10] p-6 text-center text-sm text-gray-400">
            No milestones recorded in this category for {dossier.full_name}.
          </div>
        ) : (
          <div className="relative mt-6 space-y-4 pl-6 before:absolute before:bottom-2 before:left-[9px] before:top-2 before:w-px before:bg-pit-border">
            {filteredTimeline.map((m, idx) => {
              const st = MILESTONE_STYLE[m.category] || MILESTONE_STYLE.milestone;
              const isTitle = m.category === "championship";
              return (
                <div
                  key={`${m.year}-${m.round}-${m.category}-${idx}`}
                  className={`relative rounded-xl border p-4 transition ${
                    isTitle
                      ? "border-champ-gold/45 bg-gradient-to-r from-champ-gold/[0.08] to-[#0B0D10]"
                      : "border-pit-border/80 bg-[#0B0D10]/90 hover:border-gray-600"
                  }`}
                >
                  {/* Timeline Node Dot */}
                  <span
                    className={`absolute -left-[22px] top-5 h-3 w-3 rounded-full ring-4 ${st.dot}`}
                  />

                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-sm font-black text-white tabular-nums">
                        {m.year}
                      </span>
                      <span
                        className={`rounded-full border px-2.5 py-0.5 font-mono text-[10px] font-bold uppercase tracking-wider ${st.badge}`}
                      >
                        {st.label}
                      </span>
                      <span className="font-mono text-xs text-gray-400">
                        R{String(m.round).padStart(2, "0")} · {m.race_name}
                      </span>
                    </div>
                    <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-gray-400">
                      {m.constructor_name}
                    </span>
                  </div>

                  <h3
                    className={`mt-2 text-base font-bold ${
                      isTitle ? "text-champ-gold" : "text-white"
                    }`}
                  >
                    {m.title}
                  </h3>
                  <p className="mt-1 text-sm text-gray-300">{m.detail}</p>
                </div>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}

function TelemetryBentoCard({
  label,
  value,
  subtext,
  accent,
  icon,
}: {
  label: string;
  value: string;
  subtext: string;
  accent: "gold" | "red" | "emerald" | "neutral";
  icon: React.ReactNode;
}) {
  const styles = {
    gold: {
      border: "border-champ-gold/45 border-t-champ-gold",
      icon: "text-champ-gold",
      value: "text-champ-gold",
    },
    red: {
      border: "border-pit-border border-t-f1-red",
      icon: "text-f1-red",
      value: "text-white",
    },
    emerald: {
      border: "border-pit-border border-t-emerald-400",
      icon: "text-emerald-400",
      value: "text-emerald-400",
    },
    neutral: {
      border: "border-pit-border border-t-pit-border",
      icon: "text-gray-400",
      value: "text-white",
    },
  }[accent];

  return (
    <div className={`rounded-xl border border-t-2 bg-[#151921] p-4 ${styles.border}`}>
      <div className="flex items-center justify-between gap-2">
        <span className="font-mono text-[10px] font-semibold uppercase tracking-wider text-gray-400">
          {label}
        </span>
        <span className={styles.icon}>{icon}</span>
      </div>
      <div className={`mt-2 font-mono text-2xl font-black tracking-tight tabular-nums ${styles.value}`}>
        {value}
      </div>
      <p className="mt-1 truncate text-[11px] text-gray-400">{subtext}</p>
    </div>
  );
}
