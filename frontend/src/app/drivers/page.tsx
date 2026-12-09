"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import {
  ArrowUpRight,
  Award,
  ChevronLeft,
  ChevronRight,
  Crown,
  Filter,
  RotateCcw,
  Search,
  Sparkles,
  Trophy,
  X,
} from "lucide-react";
import { api } from "@/lib/api";
import type { DriverListResponse, DriverSummary } from "@/lib/types";

const DECADES = ["All", "1950s", "1960s", "1970s", "1980s", "1990s", "2000s", "2010s", "2020s"];

const FEATURED_LEGENDS = [
  { ref: "senna", label: "Ayrton Senna" },
  { ref: "michael_schumacher", label: "M. Schumacher" },
  { ref: "hamilton", label: "Lewis Hamilton" },
  { ref: "max_verstappen", label: "Max Verstappen" },
  { ref: "fangio", label: "Juan Fangio" },
  { ref: "antonelli", label: "Kimi Antonelli" },
];

const PAGE_SIZE = 36;

export default function DriversDirectoryPage() {
  const [decade, setDecade] = useState<string>("All");
  const [nationality, setNationality] = useState<string>("All");
  const [constructorName, setConstructorName] = useState<string>("All");
  const [championsOnly, setChampionsOnly] = useState<boolean>(false);
  const [sortBy, setSortBy] = useState<string>("legacy");
  const [searchInput, setSearchInput] = useState<string>("");
  const [debouncedSearch, setDebouncedSearch] = useState<string>("");
  const [offset, setOffset] = useState<number>(0);

  const [data, setData] = useState<DriverListResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const timer = setTimeout(() => {
      setDebouncedSearch(searchInput);
      setOffset(0);
    }, 200);
    return () => clearTimeout(timer);
  }, [searchInput]);

  const fetchDrivers = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.drivers({
        decade: decade !== "All" ? decade : undefined,
        nationality: nationality !== "All" ? nationality : undefined,
        constructor: constructorName !== "All" ? constructorName : undefined,
        champions_only: championsOnly,
        search: debouncedSearch || undefined,
        sort_by: sortBy,
        limit: PAGE_SIZE,
        offset,
      });
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load F1 Driver Archive");
    } finally {
      setLoading(false);
    }
  }, [decade, nationality, constructorName, championsOnly, debouncedSearch, sortBy, offset]);

  useEffect(() => {
    void fetchDrivers();
  }, [fetchDrivers]);

  const hasActiveFilters =
    decade !== "All" ||
    nationality !== "All" ||
    constructorName !== "All" ||
    championsOnly ||
    Boolean(searchInput.trim()) ||
    sortBy !== "legacy";

  const resetFilters = () => {
    setDecade("All");
    setNationality("All");
    setConstructorName("All");
    setChampionsOnly(false);
    setSortBy("legacy");
    setSearchInput("");
    setDebouncedSearch("");
    setOffset(0);
  };

  const total = data?.total ?? 0;
  const pageStart = total === 0 ? 0 : offset + 1;
  const pageEnd = Math.min(offset + PAGE_SIZE, total);
  const hasPrev = offset > 0;
  const hasNext = offset + PAGE_SIZE < total;

  return (
    <div className="space-y-6">
      {/* Editorial Archive Masthead */}
      <section className="relative overflow-hidden rounded-2xl border border-pit-border bg-[#0A0A0C] p-6 sm:p-8">
        <div
          className="pointer-events-none absolute -right-12 -top-12 h-64 w-64 rounded-full opacity-20 blur-3xl"
          style={{
            background: "radial-gradient(circle, rgba(225,6,0,0.65) 0%, rgba(212,175,55,0.25) 55%, transparent 75%)",
          }}
        />
        <div className="relative flex flex-col gap-5 lg:flex-row lg:items-end lg:justify-between">
          <div className="max-w-3xl space-y-2">
            <div className="flex flex-wrap items-center gap-2 font-mono text-[11px] font-semibold uppercase tracking-[0.2em] text-f1-red">
              <span className="inline-block h-1.5 w-1.5 rounded-full bg-f1-red" />
              <span>1950–2026 Historical Driver Archive</span>
              <span className="text-pit-border">•</span>
              <span className="text-champ-gold">77 Championship Seasons</span>
            </div>
            <h1 className="text-3xl font-black uppercase tracking-tight text-white sm:text-4xl">
              Formula 1 Pit-Wall Driver Dossiers
            </h1>
            <p className="text-sm leading-relaxed text-gray-400">
              Complete career telemetry, 5-axis Driver Strength Index, constructor lineage, and
              tactical scouting breakdowns spanning from Giuseppe Farina&apos;s 1950 opener to the
              2026 regulation era.
            </p>
          </div>

          <div className="grid grid-cols-3 gap-2.5 sm:gap-3 lg:shrink-0">
            <div className="rounded-xl border border-pit-border bg-[#151921] px-3.5 py-2.5">
              <div className="font-mono text-[10px] uppercase tracking-wider text-gray-400">
                Indexed
              </div>
              <div className="mt-0.5 font-mono text-xl font-bold text-white tabular-nums">
                {data ? total : "—"}
              </div>
            </div>
            <div className="rounded-xl border border-champ-gold/30 bg-[#151921] px-3.5 py-2.5">
              <div className="font-mono text-[10px] uppercase tracking-wider text-champ-gold">
                Decades
              </div>
              <div className="mt-0.5 font-mono text-xl font-bold text-champ-gold tabular-nums">
                8
              </div>
            </div>
            <div className="rounded-xl border border-pit-border bg-[#151921] px-3.5 py-2.5">
              <div className="font-mono text-[10px] uppercase tracking-wider text-gray-400">
                Dataset
              </div>
              <div className="mt-0.5 font-mono text-xs font-bold uppercase text-emerald-400">
                {data?.data_source === "offline_fixture" ? "CI Fixture" : "1950–2026"}
              </div>
            </div>
          </div>
        </div>

        {/* Iconic Legend Quick-Jump Strip */}
        <div className="relative mt-5 flex flex-wrap items-center gap-2 border-t border-pit-border/70 pt-4">
          <span className="flex items-center gap-1.5 font-mono text-[10px] font-semibold uppercase tracking-widest text-gray-400">
            <Sparkles className="h-3 w-3 text-champ-gold" />
            Featured Dossiers:
          </span>
          {FEATURED_LEGENDS.map((legend) => (
            <Link
              key={legend.ref}
              href={`/drivers/${legend.ref}`}
              className="group inline-flex items-center gap-1 rounded-full border border-pit-border bg-[#151921] px-3 py-1 text-xs font-medium text-gray-200 transition hover:border-champ-gold/60 hover:text-white"
            >
              <span>{legend.label}</span>
              <ArrowUpRight className="h-3 w-3 text-gray-500 transition group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-champ-gold" />
            </Link>
          ))}
        </div>
      </section>

      {/* Era & Telemetry Filter Bar */}
      <section className="rounded-2xl border border-pit-border bg-[#151921] p-4 sm:p-5 space-y-4">
        {/* Decade Pills */}
        <div className="flex items-center gap-2 overflow-x-auto pb-1">
          <span className="flex shrink-0 items-center gap-1.5 pr-1 font-mono text-[11px] font-semibold uppercase tracking-wider text-gray-400">
            <Filter className="h-3.5 w-3.5 text-f1-red" />
            Era
          </span>
          {DECADES.map((dec) => {
            const active = decade === dec;
            return (
              <button
                key={dec}
                type="button"
                onClick={() => {
                  setDecade(dec);
                  setOffset(0);
                }}
                className={`shrink-0 rounded-lg border px-3 py-1.5 font-mono text-xs font-semibold transition ${
                  active
                    ? "border-f1-red bg-f1-red text-white shadow-[0_0_14px_rgba(225,6,0,0.35)]"
                    : "border-pit-border bg-[#0B0D10] text-gray-300 hover:border-gray-500 hover:text-white"
                }`}
              >
                {dec}
              </button>
            );
          })}
        </div>

        {/* Search + Dropdowns + Champions Toggle */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-12">
          {/* Instant Search */}
          <div className="relative sm:col-span-2 lg:col-span-4">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-gray-400" />
            <input
              type="text"
              value={searchInput}
              onChange={(e) => setSearchInput(e.target.value)}
              placeholder="Search driver, code (SEN, HAM), team..."
              aria-label="Search drivers"
              className="pit-input w-full pl-9 pr-9 bg-[#0B0D10]"
            />
            {searchInput && (
              <button
                type="button"
                onClick={() => setSearchInput("")}
                aria-label="Clear search"
                className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded p-0.5 text-gray-400 hover:text-white"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            )}
          </div>

          {/* Nationality Select */}
          <div className="lg:col-span-2">
            <select
              value={nationality}
              onChange={(e) => {
                setNationality(e.target.value);
                setOffset(0);
              }}
              aria-label="Filter by nationality"
              className="pit-input w-full bg-[#0B0D10]"
            >
              <option value="All">All Nationalities</option>
              {(data?.filters.nationalities ?? []).map((nat) => (
                <option key={nat} value={nat}>
                  {nat}
                </option>
              ))}
            </select>
          </div>

          {/* Constructor Select */}
          <div className="lg:col-span-2">
            <select
              value={constructorName}
              onChange={(e) => {
                setConstructorName(e.target.value);
                setOffset(0);
              }}
              aria-label="Filter by constructor"
              className="pit-input w-full bg-[#0B0D10]"
            >
              <option value="All">All Constructors</option>
              {(data?.filters.constructors ?? []).slice(0, 80).map((ctor) => (
                <option key={ctor} value={ctor}>
                  {ctor}
                </option>
              ))}
            </select>
          </div>

          {/* Sort Select */}
          <div className="lg:col-span-2">
            <select
              value={sortBy}
              onChange={(e) => {
                setSortBy(e.target.value);
                setOffset(0);
              }}
              aria-label="Sort drivers"
              className="pit-input w-full bg-[#0B0D10]"
            >
              <option value="legacy">Sort: Legacy Rank</option>
              <option value="championships">Sort: World Titles</option>
              <option value="wins">Sort: Race Wins</option>
              <option value="starts">Sort: Total Starts</option>
              <option value="recent">Sort: Most Recent</option>
              <option value="name">Sort: Surname A–Z</option>
            </select>
          </div>

          {/* Champions-Only Toggle */}
          <div className="lg:col-span-2">
            <button
              type="button"
              onClick={() => {
                setChampionsOnly((prev) => !prev);
                setOffset(0);
              }}
              className={`flex h-full w-full items-center justify-center gap-2 rounded-lg border px-3 py-2 text-xs font-bold uppercase tracking-wider transition ${
                championsOnly
                  ? "border-champ-gold bg-champ-gold/15 text-champ-gold shadow-[0_0_16px_rgba(212,175,55,0.22)]"
                  : "border-pit-border bg-[#0B0D10] text-gray-300 hover:border-champ-gold/50 hover:text-champ-gold"
              }`}
            >
              <Crown className="h-3.5 w-3.5" />
              <span>Champions</span>
            </button>
          </div>
        </div>

        {/* Status Bar & Reset */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-pit-border/60 pt-3 text-xs text-gray-400">
          <div className="font-mono tabular-nums">
            Showing <span className="font-semibold text-white">{pageStart}–{pageEnd}</span> of{" "}
            <span className="font-semibold text-white">{total}</span> drivers
            {decade !== "All" && <span className="ml-2 text-f1-red">[{decade}]</span>}
            {championsOnly && <span className="ml-2 text-champ-gold">[World Champions]</span>}
          </div>
          {hasActiveFilters && (
            <button
              type="button"
              onClick={resetFilters}
              className="inline-flex items-center gap-1.5 rounded-md border border-pit-border bg-[#0B0D10] px-2.5 py-1 text-xs font-medium text-gray-300 transition hover:border-f1-red/60 hover:text-white"
            >
              <RotateCcw className="h-3 w-3" />
              Reset Filters
            </button>
          )}
        </div>
      </section>

      {/* Error State */}
      {error && (
        <div className="rounded-xl border border-f1-red/40 bg-f1-red/10 p-4 text-sm text-red-200">
          <strong>Archive Unavailable:</strong> {error}. Ensure the FastAPI backend is running on{" "}
          <code className="font-mono text-xs">http://localhost:8000</code>.
        </div>
      )}

      {/* Driver Grid */}
      {loading ? (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {Array.from({ length: 9 }).map((_, idx) => (
            <div
              key={idx}
              className="h-56 animate-pulse rounded-xl border border-pit-border bg-[#151921]/80 p-5"
            >
              <div className="h-3 w-24 rounded bg-pit-border/60" />
              <div className="mt-3 h-7 w-48 rounded bg-pit-border/80" />
              <div className="mt-2 h-3 w-32 rounded bg-pit-border/50" />
              <div className="mt-8 grid grid-cols-4 gap-2">
                <div className="h-12 rounded bg-pit-border/50" />
                <div className="h-12 rounded bg-pit-border/50" />
                <div className="h-12 rounded bg-pit-border/50" />
                <div className="h-12 rounded bg-pit-border/50" />
              </div>
            </div>
          ))}
        </div>
      ) : data && data.drivers.length === 0 ? (
        <div className="rounded-2xl border border-pit-border bg-[#151921] p-12 text-center">
          <Trophy className="mx-auto h-10 w-10 text-gray-600" />
          <h3 className="mt-3 text-lg font-bold text-white">No Drivers Match Current Filters</h3>
          <p className="mt-1 text-sm text-gray-400">
            Broaden your decade, nationality, constructor, or search criteria.
          </p>
          <button type="button" onClick={resetFilters} className="pit-btn-primary mt-4">
            Clear All Filters
          </button>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {(data?.drivers ?? []).map((driver) => (
            <DriverArchiveCard key={driver.driver_ref} driver={driver} />
          ))}
        </div>
      )}

      {/* Pagination Footer */}
      {total > PAGE_SIZE && (
        <div className="flex items-center justify-between rounded-xl border border-pit-border bg-[#151921] px-4 py-3">
          <button
            type="button"
            disabled={!hasPrev}
            onClick={() => setOffset((prev) => Math.max(0, prev - PAGE_SIZE))}
            className="inline-flex items-center gap-1.5 rounded-lg border border-pit-border bg-[#0B0D10] px-3.5 py-2 text-xs font-semibold text-gray-200 transition hover:border-f1-red hover:text-white disabled:cursor-not-allowed disabled:opacity-40"
          >
            <ChevronLeft className="h-4 w-4" />
            Previous
          </button>
          <span className="font-mono text-xs text-gray-400 tabular-nums">
            Page {Math.floor(offset / PAGE_SIZE) + 1} of {Math.ceil(total / PAGE_SIZE)}
          </span>
          <button
            type="button"
            disabled={!hasNext}
            onClick={() => setOffset((prev) => prev + PAGE_SIZE)}
            className="inline-flex items-center gap-1.5 rounded-lg border border-pit-border bg-[#0B0D10] px-3.5 py-2 text-xs font-semibold text-gray-200 transition hover:border-f1-red hover:text-white disabled:cursor-not-allowed disabled:opacity-40"
          >
            Next
            <ChevronRight className="h-4 w-4" />
          </button>
        </div>
      )}
    </div>
  );
}

function DriverArchiveCard({ driver }: { driver: DriverSummary }) {
  const isChamp = driver.championships > 0;
  const watermark =
    driver.display_number != null ? String(driver.display_number) : driver.code || "F1";

  return (
    <Link
      href={`/drivers/${driver.driver_ref}`}
      className={`group relative flex flex-col justify-between overflow-hidden rounded-xl border bg-[#151921] p-5 transition duration-200 hover:-translate-y-0.5 ${
        isChamp
          ? "border-champ-gold/35 hover:border-champ-gold hover:shadow-[0_12px_32px_rgba(212,175,55,0.12)]"
          : "border-pit-border hover:border-f1-red/70 hover:shadow-[0_12px_32px_rgba(225,6,0,0.12)]"
      }`}
    >
      {/* Top Constructor Livery Bar */}
      <div
        className="absolute inset-x-0 top-0 h-[3px]"
        style={{ backgroundColor: driver.primary_color }}
      />

      {/* Giant Translucent Racing Number Watermark */}
      <div
        className={`pointer-events-none select-none absolute -right-2 -top-3 font-mono text-7xl font-black italic tracking-tighter transition duration-300 group-hover:scale-105 ${
          isChamp ? "text-champ-gold/[0.08] group-hover:text-champ-gold/[0.14]" : "text-white/[0.05] group-hover:text-white/[0.09]"
        }`}
      >
        {watermark}
      </div>

      {/* Header Row */}
      <div className="relative">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <span
              className="h-2.5 w-2.5 rounded-full"
              style={{ backgroundColor: driver.primary_color }}
            />
            <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-gray-400">
              {driver.primary_constructor}
            </span>
          </div>

          {isChamp ? (
            <span className="inline-flex items-center gap-1 rounded-full border border-champ-gold/50 bg-champ-gold/15 px-2.5 py-0.5 font-mono text-[11px] font-bold text-champ-gold">
              <Crown className="h-3 w-3" />
              {driver.championships}× WDC
            </span>
          ) : (
            <span className="rounded-full border border-pit-border bg-[#0B0D10] px-2 py-0.5 font-mono text-[10px] font-semibold text-gray-400">
              IDX {driver.overall_index.toFixed(0)}
            </span>
          )}
        </div>

        {/* Driver Name */}
        <div className="mt-3">
          <p className="text-xs font-medium uppercase tracking-widest text-gray-400">
            {driver.forename}
          </p>
          <h2 className="text-2xl font-black uppercase tracking-tight text-white transition group-hover:text-f1-red-bright">
            {driver.surname}
          </h2>
        </div>

        {/* Meta Subline */}
        <div className="mt-1.5 flex flex-wrap items-center gap-2 font-mono text-[11px] text-gray-400">
          <span>{driver.nationality}</span>
          <span className="text-pit-border">•</span>
          <span className="text-gray-200">{driver.active_years}</span>
          {driver.permanent_number != null && (
            <>
              <span className="text-pit-border">•</span>
              <span className="text-gray-300">#{driver.permanent_number}</span>
            </>
          )}
        </div>
      </div>

      {/* Telemetry Micro-Stats */}
      <div className="relative mt-5">
        <div className="grid grid-cols-4 gap-1.5 rounded-lg border border-pit-border/80 bg-[#0B0D10]/90 p-2.5">
          <div>
            <div className="font-mono text-[9px] uppercase tracking-wider text-gray-500">Wins</div>
            <div
              className={`mt-0.5 font-mono text-base font-bold tabular-nums ${
                driver.wins > 0 ? "text-white" : "text-gray-500"
              }`}
            >
              {driver.wins}
            </div>
          </div>
          <div>
            <div className="font-mono text-[9px] uppercase tracking-wider text-gray-500">Pods</div>
            <div className="mt-0.5 font-mono text-base font-bold text-gray-200 tabular-nums">
              {driver.podiums}
            </div>
          </div>
          <div>
            <div className="font-mono text-[9px] uppercase tracking-wider text-gray-500">Poles</div>
            <div className="mt-0.5 font-mono text-base font-bold text-gray-200 tabular-nums">
              {driver.pole_positions}
            </div>
          </div>
          <div>
            <div className="font-mono text-[9px] uppercase tracking-wider text-gray-500">Starts</div>
            <div className="mt-0.5 font-mono text-base font-bold text-gray-300 tabular-nums">
              {driver.total_starts}
            </div>
          </div>
        </div>

        {/* Tactical Tags & Open Link */}
        <div className="mt-3 flex items-center justify-between gap-2">
          <div className="flex flex-wrap gap-1.5">
            {driver.tactical_tags.slice(0, 2).map((tag) => (
              <span
                key={tag}
                className="rounded border border-pit-border/90 bg-[#0A0A0C] px-2 py-0.5 font-mono text-[10px] text-gray-300"
              >
                {tag}
              </span>
            ))}
          </div>
          <span className="inline-flex shrink-0 items-center gap-1 font-mono text-[11px] font-semibold uppercase tracking-wider text-gray-400 transition group-hover:text-white">
            <Award className="h-3.5 w-3.5 text-f1-red" />
            Dossier
            <ArrowUpRight className="h-3.5 w-3.5 transition group-hover:translate-x-0.5 group-hover:-translate-y-0.5" />
          </span>
        </div>
      </div>
    </Link>
  );
}
