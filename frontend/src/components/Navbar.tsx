"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { Activity, Compass, Cpu, Eye, Flag, Gauge, Layers, Trophy, Users, Wind } from "lucide-react";
import { api } from "@/lib/api";

const NAV_ITEMS = [
  { href: "/", label: "Pit Wall", icon: Flag },
  { href: "/strategy", label: "Strategy Lab", icon: Layers },
  { href: "/telemetry", label: "Telemetry", icon: Gauge },
  { href: "/aero", label: "Aero & Thermal", icon: Wind },
  { href: "/optimization", label: "Soft Opt", icon: Cpu },
  { href: "/vision", label: "Vision CV", icon: Eye },
  { href: "/planner", label: "Next Race", icon: Compass },
  { href: "/constructors", label: "Constructors", icon: Trophy },
  { href: "/drivers", label: "Drivers", icon: Users },
];

export function Navbar() {
  const pathname = usePathname();
  const [apiStatus, setApiStatus] = useState<"checking" | "online" | "offline">("checking");

  useEffect(() => {
    let active = true;
    api
      .health()
      .then((res) => {
        if (active) setApiStatus(res.status === "ok" ? "online" : "offline");
      })
      .catch(() => {
        if (active) setApiStatus("offline");
      });
    return () => {
      active = false;
    };
  }, []);

  return (
    <header className="sticky top-0 z-40 border-b border-pit-border bg-obsidian/90 backdrop-blur-xl">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3 sm:px-6 lg:px-8">
        <Link href="/" className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-f1-red font-mono text-sm font-black tracking-tighter text-white shadow-[0_0_20px_rgba(225,6,0,0.45)]">
            F1
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-sm font-bold uppercase tracking-widest text-white">
                Pit Strategist
              </span>
              <span className="rounded bg-f1-red/15 px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase text-f1-red">
                AI Wall
              </span>
            </div>
            <p className="text-[11px] text-gray-400">MaskablePPO · LightGBM · Calibrated SC</p>
          </div>
        </Link>

        <nav className="flex items-center gap-1 overflow-x-auto">
          {NAV_ITEMS.map(({ href, label, icon: Icon }) => {
            const active =
              href === "/"
                ? pathname === "/"
                : pathname === href || pathname.startsWith(`${href}/`);
            return (
              <Link
                key={href}
                href={href}
                className={`flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                  active
                    ? "bg-f1-red text-white shadow-[0_0_16px_rgba(225,6,0,0.35)]"
                    : "text-gray-300 hover:bg-carbon-light hover:text-white"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{label}</span>
              </Link>
            );
          })}
        </nav>

        <div className="hidden items-center gap-2 rounded-full border border-pit-border bg-carbon px-3 py-1 text-xs md:flex">
          <Activity
            className={`h-3.5 w-3.5 ${
              apiStatus === "online"
                ? "text-emerald-400"
                : apiStatus === "checking"
                ? "text-amber-400"
                : "text-rose-500"
            }`}
          />
          <span className="font-mono text-[11px] uppercase text-gray-300">
            API:{" "}
            <strong
              className={
                apiStatus === "online"
                  ? "text-emerald-400"
                  : apiStatus === "checking"
                  ? "text-amber-400"
                  : "text-rose-400"
              }
            >
              {apiStatus}
            </strong>
          </span>
        </div>
      </div>
    </header>
  );
}
