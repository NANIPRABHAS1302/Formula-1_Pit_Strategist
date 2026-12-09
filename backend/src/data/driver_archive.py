from __future__ import annotations

import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_F1_DIR = ROOT_DIR / "data" / "raw" / "kaggle" / "f1_1950_2026"

REQUIRED_CSV_FILES: tuple[str, ...] = (
    "drivers.csv",
    "results.csv",
    "qualifying.csv",
    "driver_standings.csv",
    "constructors.csv",
    "races.csv",
    "status.csv",
)

ALL_DECADES: tuple[str, ...] = (
    "1950s",
    "1960s",
    "1970s",
    "1980s",
    "1990s",
    "2000s",
    "2010s",
    "2020s",
)

NON_MECHANICAL_STATUS_KEYWORDS: tuple[str, ...] = (
    "finished",
    "lap",
    "accident",
    "collision",
    "spun off",
    "disqualified",
    "did not qualify",
    "did not prequalify",
    "withdrew",
    "illness",
    "excluded",
    "damage",
    "debris",
    "puncture",
    "fatal",
    "injured",
    "not classified",
)

FINISHED_STATUS_KEYWORDS: tuple[str, ...] = (
    "finished",
    "lap",
)

# Authentic historical & modern Formula 1 constructor livery colors
CONSTRUCTOR_COLORS: dict[str, str] = {
    "ferrari": "#DC0000",
    "mclaren": "#FF8000",
    "mercedes": "#00D2BE",
    "red_bull": "#3671C6",
    "williams": "#005AFF",
    "team_lotus": "#D4AF37",
    "lotus_f1": "#D4AF37",
    "lotus_racing": "#15803D",
    "renault": "#FACC15",
    "alpine": "#FF87BC",
    "aston_martin": "#229971",
    "benetton": "#00A550",
    "brabham": "#1E40AF",
    "tyrrell": "#2563EB",
    "alfa": "#991B1B",
    "alphatauri": "#5E8FAA",
    "rb": "#6692FF",
    "toro_rosso": "#469BFF",
    "sauber": "#52E252",
    "audi": "#E10600",
    "cadillac": "#D4AF37",
    "haas": "#B6BABD",
    "force_india": "#F596C8",
    "racing_point": "#F596C8",
    "jordan": "#EAB308",
    "brawn": "#C6F000",
    "bar": "#E5E7EB",
    "honda": "#DC2626",
    "toyota": "#EF4444",
    "bmw_sauber": "#3B82F6",
    "ligier": "#0284C7",
    "matra": "#1D4ED8",
    "brm": "#15803D",
    "cooper": "#166534",
    "maserati": "#B91C1C",
    "vanwall": "#14532D",
    "arrows": "#F97316",
    "minardi": "#6B7280",
    "march": "#FB923C",
    "stewart": "#E2E8F0",
    "jaguar": "#15803D",
    "prost": "#2563EB",
    "toleman": "#38BDF8",
}

# Fallback aliases used ONLY if the requested driver_ref is not an exact match in the archive
FALLBACK_DRIVER_ALIASES: dict[str, str] = {
    "verstappen": "max_verstappen",
    "schumacher": "michael_schumacher",
    "kimi_antonelli": "antonelli",
    "ayrton_senna": "senna",
    "lewis_hamilton": "hamilton",
}


def _constructor_color(constructor_ref: str) -> str:
    ref = str(constructor_ref).strip().lower()
    if ref in CONSTRUCTOR_COLORS:
        return CONSTRUCTOR_COLORS[ref]
    for prefix, color in CONSTRUCTOR_COLORS.items():
        if ref.startswith(prefix):
            return color
    return "#E10600"


def _decade_label(year: int) -> str:
    return f"{(int(year) // 10) * 10}s"


def _is_finished_status(status_text: str) -> bool:
    low = str(status_text).strip().lower()
    return any(kw in low for kw in FINISHED_STATUS_KEYWORDS)


def _is_mechanical_dnf(status_text: str) -> bool:
    low = str(status_text).strip().lower()
    if not low or low == "nan":
        return False
    return not any(kw in low for kw in NON_MECHANICAL_STATUS_KEYWORDS)


def _has_archive_csvs(f1_dir: Path) -> bool:
    return all((f1_dir / fname).exists() for fname in REQUIRED_CSV_FILES)


def _safe_int(val: Any) -> int | None:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return None
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


def _normalize_to_100(values: dict[str, float], low_pct: float = 2.0, high_pct: float = 98.5) -> dict[str, float]:
    """Robustly normalize raw scores across the field into [8.0, 99.0]."""
    if not values:
        return {}
    arr = np.array(list(values.values()), dtype=float)
    lo = float(np.percentile(arr, low_pct))
    hi = float(np.percentile(arr, high_pct))
    span = max(hi - lo, 1e-6)
    out: dict[str, float] = {}
    for key, val in values.items():
        scaled = (val - lo) / span
        # Gentle top-tail compression above 98.5th percentile so legends separate cleanly up to 99.5
        if scaled > 1.0:
            norm = 95.0 + 4.5 * math.tanh((scaled - 1.0) * 1.4)
        elif scaled < 0.0:
            norm = max(6.0, 12.0 + 6.0 * math.tanh(scaled))
        else:
            norm = 12.0 + 83.0 * scaled
        out[key] = round(float(np.clip(norm, 6.0, 99.5)), 1)
    return out


def _build_tactical_profile(
    full_name: str,
    championships: int,
    championship_years: list[int],
    wins: int,
    podiums: int,
    poles: int,
    total_starts: int,
    seasons_active: int,
    decades: list[str],
    avg_quali_pos: float | None,
    avg_finish_pos: float | None,
    avg_grid_gain: float,
    non_mech_finish_rate: float,
    constructors_count: int,
    points_constructors_count: int,
    last_year: int,
    strength_scores: dict[str, float],
) -> dict[str, Any]:
    tags: list[str] = []
    win_rate = wins / max(total_starts, 1)
    pole_rate = poles / max(total_starts, 1)
    podium_rate = podiums / max(total_starts, 1)

    if championships >= 2 and len(decades) >= 2:
        tags.append("Multi-Era Champion")
    elif championships >= 2:
        tags.append("Multiple World Champion")
    elif championships == 1:
        tags.append("World Champion")

    if pole_rate >= 0.22 or (poles >= 20 and strength_scores["qualifying_pace"] >= 88.0):
        tags.append("Qualifying Specialist")
    elif strength_scores["qualifying_pace"] >= 82.0:
        tags.append("Front-Row Force")

    if avg_grid_gain >= 1.25 or strength_scores["racecraft"] >= 84.0:
        tags.append("Sunday Climber")

    if win_rate >= 0.22 or (wins >= 25 and strength_scores["peak_dominance"] >= 90.0):
        tags.append("Relentless Dominator")
    elif podium_rate >= 0.35:
        tags.append("Podium Fixture")

    if non_mech_finish_rate >= 0.88 and total_starts >= 25:
        tags.append("Metronomic Finisher")
    elif strength_scores["consistency"] >= 82.0:
        tags.append("High-Precision Operator")

    if points_constructors_count >= 3 and seasons_active >= 8:
        tags.append("Constructor Chameleon")
    elif seasons_active >= 12 or total_starts >= 200:
        tags.append("Endurance Veteran")

    if last_year >= 2025 and seasons_active <= 3 and (wins >= 1 or podiums >= 3):
        tags.append("New-Gen Prodigy")

    if not tags:
        if avg_grid_gain > 0.3:
            tags.append("Sunday Climber")
        elif avg_quali_pos is not None and avg_quali_pos <= 10.0:
            tags.append("Midfield Qualifier")
        else:
            tags.append("Grand Prix Competitor")

    # Keep top 4 most distinctive tags
    tags = tags[:4]

    quali_vs_race_delta = (
        round(avg_quali_pos - avg_finish_pos, 2)
        if avg_quali_pos is not None and avg_finish_pos is not None
        else round(avg_grid_gain, 2)
    )

    # Determine editorial archetype
    if championships >= 4:
        archetype = "Dynasty-Defining Generational Benchmark"
    elif "Qualifying Specialist" in tags and "Relentless Dominator" in tags:
        archetype = "One-Lap Virtuoso & Relentless Front-Runner"
    elif "New-Gen Prodigy" in tags:
        archetype = "Next-Era Breakthrough Front-Runner"
    elif championships >= 1:
        archetype = "Championship-Calibre Tactical Operator"
    elif "Sunday Climber" in tags:
        archetype = "Sunday Racecraft & Strategy Maximizer"
    elif "Qualifying Specialist" in tags or "Front-Row Force" in tags:
        archetype = "High-Speed Saturday Extractor"
    elif "Metronomic Finisher" in tags:
        archetype = "Low-Variance Points Accumulator"
    else:
        archetype = "Grand Prix Grid Campaigner"

    # Data-driven summary prose
    champ_clause = (
        f"a {championships}-time World Champion ({', '.join(str(y) for y in championship_years)})"
        if championships > 0
        else f"a {seasons_active}-season Grand Prix competitor"
    )
    gain_dir = (
        f"gains an average of +{avg_grid_gain:.2f} places from grid to flag"
        if avg_grid_gain >= 0.0
        else f"converts high starting slots with a {avg_grid_gain:.2f} grid-to-finish delta"
    )
    summary = (
        f"{full_name} stands as {champ_clause}, logging {total_starts} starts, {wins} victories, "
        f"{podiums} podiums, and {poles} pole positions across {constructors_count} constructor"
        f"{'s' if constructors_count != 1 else ''}. On race day, {full_name.split()[-1]} {gain_dir} "
        f"with a {non_mech_finish_rate * 100:.1f}% non-mechanical classification rate."
    )

    strengths: list[str] = []
    if strength_scores["qualifying_pace"] >= 80.0:
        strengths.append(
            f"Saturday track position leverage: {poles} poles ({pole_rate * 100:.1f}% rate) and {avg_quali_pos:.1f} avg qualifying slot."
            if avg_quali_pos is not None
            else f"Elite Saturday execution with {poles} career pole positions."
        )
    if avg_grid_gain >= 0.5:
        strengths.append(
            f"Positive Sunday progression averaging +{avg_grid_gain:.2f} positions gained per classified start."
        )
    if non_mech_finish_rate >= 0.80:
        strengths.append(
            f"High mechanical-adjusted reliability: {non_mech_finish_rate * 100:.1f}% finish rate when hardware holds."
        )
    if podiums > 0:
        strengths.append(
            f"Front-pack conversion: {podiums} podiums ({podium_rate * 100:.1f}% of starts) and {wins} wins ({win_rate * 100:.1f}%)."
        )
    if points_constructors_count >= 2:
        strengths.append(
            f"Cross-chassis adaptability: scored championship points with {points_constructors_count} different constructors."
        )
    if not strengths:
        strengths.append(f"Competed across {seasons_active} season{'s' if seasons_active != 1 else ''} in the {decades[0]} era.")

    # Pit-wall tactical notes
    strategy_notes: list[str] = []
    if avg_quali_pos is not None and avg_quali_pos <= 4.5:
        strategy_notes.append(
            "Clean-air control specialist — favors defensive pit-window coverage against undercuts rather than high-variance overcuts."
        )
    elif avg_grid_gain >= 1.0:
        strategy_notes.append(
            "Strong tyre-life extension and traffic overtaking profile — rewards offset compounds and aggressive Safety Car opportunistic stops."
        )
    else:
        strategy_notes.append(
            "Track-position sensitive profile — benefits from clean pit-stop execution and avoiding dirty-air DRS trains."
        )

    if non_mech_finish_rate >= 0.85:
        strategy_notes.append(
            "Low incident-attrition profile allows running tighter thermal and fuel margins deep into final stints."
        )
    else:
        strategy_notes.append(
            "Higher attrition historical era/profile — strategic value spikes when capitalizing on late-race Safety Car neutralization."
        )

    return {
        "archetype": archetype,
        "tags": tags,
        "quali_vs_race_delta": quali_vs_race_delta,
        "summary": summary,
        "strengths": strengths[:3],
        "strategy_notes": strategy_notes,
    }


def _build_offline_fixture_archive() -> dict[str, Any]:
    """
    Clean deterministic offline fixture for CI environments where Kaggle CSVs are absent.
    Features Ayrton Senna, Michael Schumacher, Lewis Hamilton, Max Verstappen, and Kimi Antonelli.
    """
    fixture_specs = [
        {
            "driver_ref": "senna",
            "forename": "Ayrton",
            "surname": "Senna",
            "code": "SEN",
            "nationality": "Brazilian",
            "dob": "1960-03-21",
            "url": "https://en.wikipedia.org/wiki/Ayrton_Senna",
            "permanent_number": None,
            "display_number": 12,
            "first_year": 1984,
            "last_year": 1994,
            "seasons_active": 11,
            "decades": ["1980s", "1990s"],
            "championships": 3,
            "championship_years": [1988, 1990, 1991],
            "wins": 41,
            "podiums": 80,
            "pole_positions": 65,
            "fastest_laps": 19,
            "total_starts": 161,
            "total_points": 614.0,
            "avg_grid_to_finish_gain": 0.42,
            "avg_qualifying_pos": 3.1,
            "avg_finish_pos": 2.7,
            "finish_rate_pct": 66.5,
            "non_mech_finish_rate_pct": 89.2,
            "primary_constructor": "McLaren",
            "primary_constructor_ref": "mclaren",
            "primary_color": "#FF8000",
            "strength_scores": {
                "qualifying_pace": 99.1,
                "racecraft": 89.4,
                "consistency": 84.5,
                "peak_dominance": 96.4,
                "longevity_adaptability": 86.2,
            },
            "constructor_lineage": [
                {"constructor_ref": "toleman", "constructor_name": "Toleman", "color": "#38BDF8", "start_year": 1984, "end_year": 1984, "years_label": "1984", "starts": 14, "wins": 0, "podiums": 3, "championships": 0},
                {"constructor_ref": "team_lotus", "constructor_name": "Team Lotus", "color": "#D4AF37", "start_year": 1985, "end_year": 1987, "years_label": "1985–1987", "starts": 48, "wins": 6, "podiums": 22, "championships": 0},
                {"constructor_ref": "mclaren", "constructor_name": "McLaren", "color": "#FF8000", "start_year": 1988, "end_year": 1993, "years_label": "1988–1993", "starts": 96, "wins": 35, "podiums": 55, "championships": 3},
                {"constructor_ref": "williams", "constructor_name": "Williams", "color": "#005AFF", "start_year": 1994, "end_year": 1994, "years_label": "1994", "starts": 3, "wins": 0, "podiums": 0, "championships": 0},
            ],
            "career_timeline": [
                {"year": 1984, "date": "1984-03-25", "round": 1, "race_name": "Brazilian Grand Prix", "category": "debut", "title": "Formula 1 Debut", "detail": "Debuted with Toleman at Jacarepagua.", "constructor_name": "Toleman"},
                {"year": 1984, "date": "1984-06-03", "round": 6, "race_name": "Monaco Grand Prix", "category": "first_podium", "title": "Maiden F1 Podium (P2)", "detail": "Charged from P13 to P2 in torrential rain for Toleman.", "constructor_name": "Toleman"},
                {"year": 1985, "date": "1985-04-21", "round": 2, "race_name": "Portuguese Grand Prix", "category": "first_win", "title": "Maiden Grand Prix Victory", "detail": "Dominant wet-weather pole-to-flag victory for Team Lotus.", "constructor_name": "Team Lotus"},
                {"year": 1988, "date": "1988-10-30", "round": 15, "race_name": "Japanese Grand Prix", "category": "championship", "title": "1st World Championship", "detail": "Clinched maiden title with McLaren (8 wins).", "constructor_name": "McLaren"},
                {"year": 1990, "date": "1990-10-21", "round": 15, "race_name": "Japanese Grand Prix", "category": "championship", "title": "2nd World Championship", "detail": "Secured second title with McLaren (6 wins).", "constructor_name": "McLaren"},
                {"year": 1991, "date": "1991-10-20", "round": 15, "race_name": "Japanese Grand Prix", "category": "championship", "title": "3rd World Championship", "detail": "Captured third World Championship with McLaren (7 wins).", "constructor_name": "McLaren"},
                {"year": 1994, "date": "1994-05-01", "round": 3, "race_name": "San Marino Grand Prix", "category": "final_race", "title": "Final Grand Prix Start", "detail": "Started from 65th career pole position with Williams.", "constructor_name": "Williams"},
            ],
        },
        {
            "driver_ref": "michael_schumacher",
            "forename": "Michael",
            "surname": "Schumacher",
            "code": "MSC",
            "nationality": "German",
            "dob": "1969-01-03",
            "url": "https://en.wikipedia.org/wiki/Michael_Schumacher",
            "permanent_number": None,
            "display_number": 1,
            "first_year": 1991,
            "last_year": 2012,
            "seasons_active": 19,
            "decades": ["1990s", "2000s", "2010s"],
            "championships": 7,
            "championship_years": [1994, 1995, 2000, 2001, 2002, 2003, 2004],
            "wins": 91,
            "podiums": 155,
            "pole_positions": 68,
            "fastest_laps": 77,
            "total_starts": 308,
            "total_points": 1566.0,
            "avg_grid_to_finish_gain": 1.38,
            "avg_qualifying_pos": 4.9,
            "avg_finish_pos": 3.5,
            "finish_rate_pct": 77.9,
            "non_mech_finish_rate_pct": 91.8,
            "primary_constructor": "Ferrari",
            "primary_constructor_ref": "ferrari",
            "primary_color": "#DC0000",
            "strength_scores": {
                "qualifying_pace": 94.8,
                "racecraft": 94.2,
                "consistency": 93.4,
                "peak_dominance": 98.8,
                "longevity_adaptability": 97.6,
            },
            "constructor_lineage": [
                {"constructor_ref": "jordan", "constructor_name": "Jordan", "color": "#EAB308", "start_year": 1991, "end_year": 1991, "years_label": "1991", "starts": 1, "wins": 0, "podiums": 0, "championships": 0},
                {"constructor_ref": "benetton", "constructor_name": "Benetton", "color": "#00A550", "start_year": 1991, "end_year": 1995, "years_label": "1991–1995", "starts": 68, "wins": 19, "podiums": 38, "championships": 2},
                {"constructor_ref": "ferrari", "constructor_name": "Ferrari", "color": "#DC0000", "start_year": 1996, "end_year": 2006, "years_label": "1996–2006", "starts": 181, "wins": 72, "podiums": 116, "championships": 5},
                {"constructor_ref": "mercedes", "constructor_name": "Mercedes", "color": "#00D2BE", "start_year": 2010, "end_year": 2012, "years_label": "2010–2012", "starts": 58, "wins": 0, "podiums": 1, "championships": 0},
            ],
            "career_timeline": [
                {"year": 1991, "date": "1991-08-25", "round": 11, "race_name": "Belgian Grand Prix", "category": "debut", "title": "Formula 1 Debut", "detail": "Qualified P7 on debut with Jordan at Spa-Francorchamps.", "constructor_name": "Jordan"},
                {"year": 1992, "date": "1992-03-22", "round": 2, "race_name": "Mexican Grand Prix", "category": "first_podium", "title": "Maiden F1 Podium (P3)", "detail": "Scored first podium with Benetton.", "constructor_name": "Benetton"},
                {"year": 1992, "date": "1992-08-30", "round": 12, "race_name": "Belgian Grand Prix", "category": "first_win", "title": "Maiden Grand Prix Victory", "detail": "Claimed first F1 win at Spa-Francorchamps for Benetton.", "constructor_name": "Benetton"},
                {"year": 1994, "date": "1994-11-13", "round": 16, "race_name": "Australian Grand Prix", "category": "championship", "title": "1st World Championship", "detail": "Won maiden title with Benetton (8 wins).", "constructor_name": "Benetton"},
                {"year": 1996, "date": "1996-03-10", "round": 1, "race_name": "Australian Grand Prix", "category": "transfer", "title": "Joined Ferrari", "detail": "Moved to Scuderia Ferrari, sparking a historic 5-title dynasty.", "constructor_name": "Ferrari"},
                {"year": 2000, "date": "2000-10-08", "round": 16, "race_name": "Japanese Grand Prix", "category": "championship", "title": "3rd World Championship", "detail": "Ended Ferrari's 21-year drivers' title drought.", "constructor_name": "Ferrari"},
                {"year": 2004, "date": "2004-10-24", "round": 18, "race_name": "Brazilian Grand Prix", "category": "championship", "title": "7th World Championship", "detail": "Record seventh crown with 13 victories in 2004.", "constructor_name": "Ferrari"},
                {"year": 2012, "date": "2012-11-25", "round": 20, "race_name": "Brazilian Grand Prix", "category": "final_race", "title": "Final Grand Prix Start", "detail": "Finished P7 at Interlagos for Mercedes.", "constructor_name": "Mercedes"},
            ],
        },
        {
            "driver_ref": "hamilton",
            "forename": "Lewis",
            "surname": "Hamilton",
            "code": "HAM",
            "nationality": "British",
            "dob": "1985-01-07",
            "url": "https://en.wikipedia.org/wiki/Lewis_Hamilton",
            "permanent_number": 44,
            "display_number": 44,
            "first_year": 2007,
            "last_year": 2026,
            "seasons_active": 20,
            "decades": ["2000s", "2010s", "2020s"],
            "championships": 7,
            "championship_years": [2008, 2014, 2015, 2017, 2018, 2019, 2020],
            "wins": 106,
            "podiums": 209,
            "pole_positions": 105,
            "fastest_laps": 70,
            "total_starts": 400,
            "total_points": 5060.5,
            "avg_grid_to_finish_gain": 0.88,
            "avg_qualifying_pos": 4.1,
            "avg_finish_pos": 3.4,
            "finish_rate_pct": 91.5,
            "non_mech_finish_rate_pct": 95.8,
            "primary_constructor": "Mercedes",
            "primary_constructor_ref": "mercedes",
            "primary_color": "#00D2BE",
            "strength_scores": {
                "qualifying_pace": 98.2,
                "racecraft": 94.5,
                "consistency": 97.9,
                "peak_dominance": 99.1,
                "longevity_adaptability": 99.4,
            },
            "constructor_lineage": [
                {"constructor_ref": "mclaren", "constructor_name": "McLaren", "color": "#FF8000", "start_year": 2007, "end_year": 2012, "years_label": "2007–2012", "starts": 110, "wins": 21, "podiums": 49, "championships": 1},
                {"constructor_ref": "mercedes", "constructor_name": "Mercedes", "color": "#00D2BE", "start_year": 2013, "end_year": 2024, "years_label": "2013–2024", "starts": 246, "wins": 84, "podiums": 153, "championships": 6},
                {"constructor_ref": "ferrari", "constructor_name": "Ferrari", "color": "#DC0000", "start_year": 2025, "end_year": 2026, "years_label": "2025–2026", "starts": 44, "wins": 1, "podiums": 7, "championships": 0},
            ],
            "career_timeline": [
                {"year": 2007, "date": "2007-03-18", "round": 1, "race_name": "Australian Grand Prix", "category": "debut", "title": "Formula 1 Debut & Maiden Podium", "detail": "Finished P3 on debut for McLaren in Melbourne.", "constructor_name": "McLaren"},
                {"year": 2007, "date": "2007-06-10", "round": 6, "race_name": "Canadian Grand Prix", "category": "first_win", "title": "Maiden Grand Prix Victory", "detail": "Won from pole position in Montreal for McLaren.", "constructor_name": "McLaren"},
                {"year": 2008, "date": "2008-11-02", "round": 18, "race_name": "Brazilian Grand Prix", "category": "championship", "title": "1st World Championship", "detail": "Clinched maiden title on the final lap at Interlagos.", "constructor_name": "McLaren"},
                {"year": 2013, "date": "2013-03-17", "round": 1, "race_name": "Australian Grand Prix", "category": "transfer", "title": "Joined Mercedes", "detail": "Transferred to Mercedes-AMG Petronas ahead of the hybrid era.", "constructor_name": "Mercedes"},
                {"year": 2014, "date": "2014-11-23", "round": 19, "race_name": "Abu Dhabi Grand Prix", "category": "championship", "title": "2nd World Championship", "detail": "11 wins to open Mercedes' hybrid-era dominance.", "constructor_name": "Mercedes"},
                {"year": 2020, "date": "2020-12-13", "round": 17, "race_name": "Abu Dhabi Grand Prix", "category": "championship", "title": "7th World Championship", "detail": "Equalled the all-time record with seven World Championships.", "constructor_name": "Mercedes"},
                {"year": 2025, "date": "2025-03-16", "round": 1, "race_name": "Australian Grand Prix", "category": "transfer", "title": "Joined Ferrari", "detail": "Blockbuster switch to Scuderia Ferrari.", "constructor_name": "Ferrari"},
                {"year": 2026, "date": "2026-11-08", "round": 20, "race_name": "Brazilian Grand Prix", "category": "final_race", "title": "Latest Grand Prix Start (2026)", "detail": "Reached 400 Grand Prix starts in the 2026 season.", "constructor_name": "Ferrari"},
            ],
        },
        {
            "driver_ref": "max_verstappen",
            "forename": "Max",
            "surname": "Verstappen",
            "code": "VER",
            "nationality": "Dutch",
            "dob": "1997-09-30",
            "url": "https://en.wikipedia.org/wiki/Max_Verstappen",
            "permanent_number": 3,
            "display_number": 33,
            "first_year": 2015,
            "last_year": 2026,
            "seasons_active": 12,
            "decades": ["2010s", "2020s"],
            "championships": 4,
            "championship_years": [2021, 2022, 2023, 2024],
            "wins": 74,
            "podiums": 139,
            "pole_positions": 50,
            "fastest_laps": 38,
            "total_starts": 253,
            "total_points": 3600.5,
            "avg_grid_to_finish_gain": 1.32,
            "avg_qualifying_pos": 4.4,
            "avg_finish_pos": 3.1,
            "finish_rate_pct": 87.4,
            "non_mech_finish_rate_pct": 94.6,
            "primary_constructor": "Red Bull",
            "primary_constructor_ref": "red_bull",
            "primary_color": "#3671C6",
            "strength_scores": {
                "qualifying_pace": 96.1,
                "racecraft": 96.8,
                "consistency": 95.6,
                "peak_dominance": 98.4,
                "longevity_adaptability": 92.8,
            },
            "constructor_lineage": [
                {"constructor_ref": "toro_rosso", "constructor_name": "Toro Rosso", "color": "#469BFF", "start_year": 2015, "end_year": 2016, "years_label": "2015–2016", "starts": 23, "wins": 0, "podiums": 0, "championships": 0},
                {"constructor_ref": "red_bull", "constructor_name": "Red Bull", "color": "#3671C6", "start_year": 2016, "end_year": 2026, "years_label": "2016–2026", "starts": 230, "wins": 74, "podiums": 139, "championships": 4},
            ],
            "career_timeline": [
                {"year": 2015, "date": "2015-03-15", "round": 1, "race_name": "Australian Grand Prix", "category": "debut", "title": "Youngest F1 Debutant", "detail": "Debuted at age 17 with Toro Rosso.", "constructor_name": "Toro Rosso"},
                {"year": 2016, "date": "2016-05-15", "round": 5, "race_name": "Spanish Grand Prix", "category": "first_win", "title": "Maiden Victory on Red Bull Debut", "detail": "Became F1's youngest race winner in Barcelona.", "constructor_name": "Red Bull"},
                {"year": 2021, "date": "2021-12-12", "round": 22, "race_name": "Abu Dhabi Grand Prix", "category": "championship", "title": "1st World Championship", "detail": "Won dramatic 2021 title with 10 victories.", "constructor_name": "Red Bull"},
                {"year": 2022, "date": "2022-11-20", "round": 22, "race_name": "Abu Dhabi Grand Prix", "category": "championship", "title": "2nd World Championship", "detail": "Dominated ground-effect reset with 15 victories.", "constructor_name": "Red Bull"},
                {"year": 2023, "date": "2023-11-26", "round": 22, "race_name": "Abu Dhabi Grand Prix", "category": "championship", "title": "3rd World Championship", "detail": "Historic 19-win campaign with 575 points.", "constructor_name": "Red Bull"},
                {"year": 2024, "date": "2024-12-08", "round": 24, "race_name": "Abu Dhabi Grand Prix", "category": "championship", "title": "4th World Championship", "detail": "Secured four consecutive titles with Red Bull.", "constructor_name": "Red Bull"},
                {"year": 2026, "date": "2026-11-08", "round": 20, "race_name": "Brazilian Grand Prix", "category": "final_race", "title": "Latest Grand Prix Start (2026)", "detail": "Active lead driver for Red Bull Racing in 2026.", "constructor_name": "Red Bull"},
            ],
        },
        {
            "driver_ref": "antonelli",
            "forename": "Andrea Kimi",
            "surname": "Antonelli",
            "code": "ANT",
            "nationality": "Italian",
            "dob": "2006-08-25",
            "url": "https://en.wikipedia.org/wiki/Andrea_Kimi_Antonelli",
            "permanent_number": 12,
            "display_number": 12,
            "first_year": 2025,
            "last_year": 2026,
            "seasons_active": 2,
            "decades": ["2020s"],
            "championships": 1,
            "championship_years": [2026],
            "wins": 9,
            "podiums": 19,
            "pole_positions": 7,
            "fastest_laps": 11,
            "total_starts": 44,
            "total_points": 540.0,
            "avg_grid_to_finish_gain": 1.15,
            "avg_qualifying_pos": 4.8,
            "avg_finish_pos": 3.7,
            "finish_rate_pct": 90.9,
            "non_mech_finish_rate_pct": 95.2,
            "primary_constructor": "Mercedes",
            "primary_constructor_ref": "mercedes",
            "primary_color": "#00D2BE",
            "strength_scores": {
                "qualifying_pace": 89.6,
                "racecraft": 91.2,
                "consistency": 90.4,
                "peak_dominance": 91.8,
                "longevity_adaptability": 64.5,
            },
            "constructor_lineage": [
                {"constructor_ref": "mercedes", "constructor_name": "Mercedes", "color": "#00D2BE", "start_year": 2025, "end_year": 2026, "years_label": "2025–2026", "starts": 44, "wins": 9, "podiums": 19, "championships": 1},
            ],
            "career_timeline": [
                {"year": 2025, "date": "2025-03-16", "round": 1, "race_name": "Australian Grand Prix", "category": "debut", "title": "Formula 1 Debut", "detail": "Debuted with Mercedes-AMG Petronas F1 Team.", "constructor_name": "Mercedes"},
                {"year": 2025, "date": "2025-06-15", "round": 10, "race_name": "Canadian Grand Prix", "category": "first_podium", "title": "Maiden F1 Podium", "detail": "Breakthrough rookie podium for Mercedes.", "constructor_name": "Mercedes"},
                {"year": 2026, "date": "2026-03-08", "round": 1, "race_name": "Australian Grand Prix", "category": "first_win", "title": "Maiden Grand Prix Victory", "detail": "Opened the 2026 PU regulation era with victory.", "constructor_name": "Mercedes"},
                {"year": 2026, "date": "2026-11-08", "round": 20, "race_name": "Brazilian Grand Prix", "category": "championship", "title": "1st World Championship", "detail": "Crowned 2026 World Champion with Mercedes (9 wins, 390 pts).", "constructor_name": "Mercedes"},
            ],
        },
    ]

    dossiers: dict[str, dict[str, Any]] = {}
    for spec in fixture_specs:
        full_name = f"{spec['forename']} {spec['surname']}"
        scores = spec["strength_scores"]
        overall = round(float(np.mean(list(scores.values()))), 1)
        strength_index = {
            **scores,
            "overall_index": overall,
            "axes": [
                {"axis": "Qualifying Pace", "score": scores["qualifying_pace"], "field_avg": 52.0},
                {"axis": "Racecraft", "score": scores["racecraft"], "field_avg": 52.0},
                {"axis": "Consistency", "score": scores["consistency"], "field_avg": 52.0},
                {"axis": "Peak Dominance", "score": scores["peak_dominance"], "field_avg": 45.0},
                {"axis": "Longevity & Adaptability", "score": scores["longevity_adaptability"], "field_avg": 48.0},
            ],
        }
        tactical = _build_tactical_profile(
            full_name=full_name,
            championships=spec["championships"],
            championship_years=spec["championship_years"],
            wins=spec["wins"],
            podiums=spec["podiums"],
            poles=spec["pole_positions"],
            total_starts=spec["total_starts"],
            seasons_active=spec["seasons_active"],
            decades=spec["decades"],
            avg_quali_pos=spec["avg_qualifying_pos"],
            avg_finish_pos=spec["avg_finish_pos"],
            avg_grid_gain=spec["avg_grid_to_finish_gain"],
            non_mech_finish_rate=spec["non_mech_finish_rate_pct"] / 100.0,
            constructors_count=len(spec["constructor_lineage"]),
            points_constructors_count=len(spec["constructor_lineage"]),
            last_year=spec["last_year"],
            strength_scores=scores,
        )
        dossiers[spec["driver_ref"]] = {
            "driver_ref": spec["driver_ref"],
            "full_name": full_name,
            "forename": spec["forename"],
            "surname": spec["surname"],
            "code": spec["code"],
            "nationality": spec["nationality"],
            "dob": spec["dob"],
            "url": spec["url"],
            "permanent_number": spec["permanent_number"],
            "display_number": spec["display_number"],
            "first_year": spec["first_year"],
            "last_year": spec["last_year"],
            "active_years": f"{spec['first_year']}–{spec['last_year']}",
            "seasons_active": spec["seasons_active"],
            "decades": spec["decades"],
            "championships": spec["championships"],
            "championship_years": spec["championship_years"],
            "wins": spec["wins"],
            "podiums": spec["podiums"],
            "pole_positions": spec["pole_positions"],
            "fastest_laps": spec["fastest_laps"],
            "total_starts": spec["total_starts"],
            "total_points": spec["total_points"],
            "avg_grid_to_finish_gain": spec["avg_grid_to_finish_gain"],
            "avg_qualifying_pos": spec["avg_qualifying_pos"],
            "avg_finish_pos": spec["avg_finish_pos"],
            "finish_rate_pct": spec["finish_rate_pct"],
            "non_mech_finish_rate_pct": spec["non_mech_finish_rate_pct"],
            "primary_constructor": spec["primary_constructor"],
            "primary_constructor_ref": spec["primary_constructor_ref"],
            "primary_color": spec["primary_color"],
            "constructors_driven": [c["constructor_name"] for c in spec["constructor_lineage"]],
            "constructor_refs_driven": [c["constructor_ref"] for c in spec["constructor_lineage"]],
            "strength_index": strength_index,
            "constructor_lineage": spec["constructor_lineage"],
            "career_timeline": spec["career_timeline"],
            "tactical_profile": tactical,
            "data_source": "offline_fixture",
        }

    nationalities = sorted({d["nationality"] for d in dossiers.values()})
    constructors = sorted({c["constructor_name"] for d in dossiers.values() for c in d["constructor_lineage"]})
    decades = [dec for dec in ALL_DECADES if any(dec in d["decades"] for d in dossiers.values())]
    return {
        "data_source": "offline_fixture",
        "dossiers": dossiers,
        "filters": {
            "decades": decades,
            "nationalities": nationalities,
            "constructors": constructors,
        },
    }


def _build_archive_from_csvs(f1_dir: Path) -> dict[str, Any]:
    """Compute complete 1950-2026 F1 historical driver archive from real Kaggle/Jolpica CSVs."""
    na_vals = [r"\N", "NA", ""]
    drivers = pd.read_csv(f1_dir / "drivers.csv", na_values=na_vals)
    results = pd.read_csv(f1_dir / "results.csv", na_values=na_vals)
    qualifying = pd.read_csv(f1_dir / "qualifying.csv", na_values=na_vals)
    driver_standings = pd.read_csv(f1_dir / "driver_standings.csv", na_values=na_vals)
    constructors = pd.read_csv(f1_dir / "constructors.csv", na_values=na_vals)
    races = pd.read_csv(f1_dir / "races.csv", na_values=na_vals)
    status = pd.read_csv(f1_dir / "status.csv", na_values=na_vals)

    # 1. Identify World Champions per season from final round in driver_standings.csv
    ds_races = driver_standings.merge(
        races[["raceId", "year", "round", "name", "date"]],
        on="raceId",
        how="inner",
    )
    max_round_by_year = ds_races.groupby("year")["round"].transform("max")
    final_standings = ds_races[ds_races["round"] == max_round_by_year]
    champ_rows = final_standings[final_standings["position"] == 1].merge(
        drivers[["driverId", "driverRef"]],
        on="driverId",
        how="inner",
    )

    champ_years_by_driver: dict[str, list[int]] = {}
    champ_meta_by_driver_year: dict[tuple[str, int], dict[str, Any]] = {}
    for _, row in champ_rows.sort_values("year").iterrows():
        dref = str(row["driverRef"])
        yr = int(row["year"])
        champ_years_by_driver.setdefault(dref, []).append(yr)
        champ_meta_by_driver_year[(dref, yr)] = {
            "year": yr,
            "round": int(row["round"]),
            "race_name": str(row["name"]),
            "date": str(row["date"]) if pd.notna(row["date"]) else f"{yr}-11-01",
            "points": float(row["points"]) if pd.notna(row["points"]) else 0.0,
            "wins": int(row["wins"]) if pd.notna(row["wins"]) else 0,
        }

    # 2. Merge results with races, drivers, constructors, status, and qualifying
    quali_dedup = (
        qualifying[["raceId", "driverId", "position"]]
        .rename(columns={"position": "quali_pos"})
        .drop_duplicates(subset=["raceId", "driverId"], keep="first")
    )

    res = (
        results.merge(
            races[["raceId", "year", "round", "name", "date"]].rename(columns={"name": "race_name"}),
            on="raceId",
            how="inner",
        )
        .merge(
            drivers[["driverId", "driverRef", "number", "code", "forename", "surname", "dob", "nationality", "url"]].rename(
                columns={"number": "perm_number"}
            ),
            on="driverId",
            how="inner",
        )
        .merge(
            constructors[["constructorId", "constructorRef", "name"]].rename(columns={"name": "constructor_name"}),
            on="constructorId",
            how="left",
        )
        .merge(status[["statusId", "status"]], on="statusId", how="left")
        .merge(quali_dedup, on=["raceId", "driverId"], how="left")
    )

    # Numeric coercions
    res["year"] = pd.to_numeric(res["year"], errors="coerce").fillna(0).astype(int)
    res["round"] = pd.to_numeric(res["round"], errors="coerce").fillna(0).astype(int)
    res["grid_num"] = pd.to_numeric(res["grid"], errors="coerce").fillna(0).astype(int)
    res["pos_order"] = pd.to_numeric(res["positionOrder"], errors="coerce")
    res["pos_classified"] = pd.to_numeric(res["position"], errors="coerce")
    res["points_num"] = pd.to_numeric(res["points"], errors="coerce").fillna(0.0)
    res["rank_num"] = pd.to_numeric(res["rank"], errors="coerce")
    res["quali_pos_num"] = pd.to_numeric(res["quali_pos"], errors="coerce")
    res["car_number"] = pd.to_numeric(res["number"], errors="coerce")
    res["status_str"] = res["status"].fillna("Unknown").astype(str)

    # Field size per race for fair cross-era qualifying/finish normalization
    res["field_size"] = res.groupby("raceId")["driverId"].transform("count").clip(lower=10)

    # Effective qualifying position: qualifying.csv position where available, else grid >= 1
    res["eff_quali_pos"] = res["quali_pos_num"].where(
        res["quali_pos_num"] >= 1,
        res["grid_num"].where(res["grid_num"] >= 1, np.nan),
    )

    # Status classification flags
    res["is_finished"] = res["status_str"].map(_is_finished_status)
    res["is_mech_dnf"] = res["status_str"].map(_is_mechanical_dnf)
    res["is_classified"] = res["pos_classified"].notna()
    res["is_win"] = (res["pos_order"] == 1) & res["is_classified"]
    res["is_podium"] = (res["pos_order"] <= 3) & res["is_classified"]
    res["is_top5"] = (res["pos_order"] <= 5) & res["is_classified"]
    res["is_pole"] = res["grid_num"] == 1
    res["is_front_row"] = (res["eff_quali_pos"] <= 2) & res["eff_quali_pos"].notna()
    res["is_fastest_lap"] = res["rank_num"] == 1
    res["is_points"] = res["points_num"] > 0

    # Grid-to-finish gain on classified race starts (grid >= 1 and classified finish)
    # Using classified finishes avoids a single Lap-1 collision from P1 distorting racecraft by -20 places.
    valid_gain_mask = (res["grid_num"] >= 1) & res["is_classified"] & res["pos_order"].notna()
    res["grid_gain"] = np.where(valid_gain_mask, res["grid_num"] - res["pos_order"], np.nan)
    # Ceiling-adjusted racecraft gain: holding P1/P2/P3 from the front row gets credit for defending track position
    front_hold = valid_gain_mask & (res["grid_num"] <= 3) & (res["pos_order"] <= res["grid_num"])
    res["adj_race_gain"] = np.where(
        front_hold,
        res["grid_gain"] + (4.0 - res["grid_num"]) * 0.85,
        res["grid_gain"],
    )
    res["rel_quali_score"] = np.where(
        res["eff_quali_pos"].notna(),
        1.0 - (res["eff_quali_pos"] - 1.0) / np.maximum(res["field_size"] - 1.0, 1.0),
        np.nan,
    )
    res["rel_finish_score"] = np.where(
        res["pos_order"].notna() & res["is_classified"],
        1.0 - (res["pos_order"] - 1.0) / np.maximum(res["field_size"] - 1.0, 1.0),
        np.nan,
    )

    # Sort chronologically once for fast per-driver timeline & lineage extraction
    res = res.sort_values(["driverRef", "year", "round", "resultId"]).reset_index(drop=True)

    # First pass: compute raw career metrics & raw 5-axis components for every driver
    raw_records: dict[str, dict[str, Any]] = {}
    raw_quali: dict[str, float] = {}
    raw_racecraft: dict[str, float] = {}
    raw_consistency: dict[str, float] = {}
    raw_dominance: dict[str, float] = {}
    raw_longevity: dict[str, float] = {}

    for dref, grp in res.groupby("driverRef", sort=False):
        dref_str = str(dref)
        n_starts = int(len(grp))
        if n_starts == 0:
            continue

        first_row = grp.iloc[0]
        forename = str(first_row["forename"]) if pd.notna(first_row["forename"]) else ""
        surname = str(first_row["surname"]) if pd.notna(first_row["surname"]) else dref_str.title()
        full_name = f"{forename} {surname}".strip()
        code = str(first_row["code"]) if pd.notna(first_row["code"]) else surname[:3].upper()
        nationality = str(first_row["nationality"]) if pd.notna(first_row["nationality"]) else "Unknown"
        dob = str(first_row["dob"]) if pd.notna(first_row["dob"]) else None
        url = str(first_row["url"]) if pd.notna(first_row["url"]) else None

        perm_num = _safe_int(first_row["perm_number"])
        car_nums = grp["car_number"].dropna()
        mode_num = _safe_int(car_nums.mode().iloc[0]) if not car_nums.empty else None
        display_num = perm_num if perm_num is not None else mode_num

        years_sorted = sorted({int(y) for y in grp["year"].tolist() if y > 0})
        first_year = years_sorted[0]
        last_year = years_sorted[-1]
        seasons_active = len(years_sorted)
        active_years = f"{first_year}–{last_year}" if first_year != last_year else str(first_year)
        decades = sorted({_decade_label(y) for y in years_sorted})

        champ_years = sorted(set(champ_years_by_driver.get(dref_str, [])))
        championships = len(champ_years)

        wins = int(grp["is_win"].sum())
        podiums = int(grp["is_podium"].sum())
        top5s = int(grp["is_top5"].sum())
        poles = int(grp["is_pole"].sum())
        front_rows = int(grp["is_front_row"].sum())
        fastest_laps = int(grp["is_fastest_lap"].sum())
        total_points = round(float(grp["points_num"].sum()), 1)
        points_finishes = int(grp["is_points"].sum())

        valid_quali = grp["eff_quali_pos"].dropna()
        avg_quali_pos = round(float(valid_quali.mean()), 2) if not valid_quali.empty else None

        classified_finishes = grp.loc[grp["is_classified"], "pos_order"].dropna()
        avg_finish_pos = round(float(classified_finishes.mean()), 2) if not classified_finishes.empty else None

        valid_gains = grp["grid_gain"].dropna()
        avg_grid_gain = round(float(valid_gains.mean()), 2) if not valid_gains.empty else 0.0

        finish_rate = float(grp["is_finished"].mean())
        non_mech = grp[~grp["is_mech_dnf"]]
        non_mech_finish_rate = float(non_mech["is_finished"].mean()) if len(non_mech) > 0 else finish_rate

        # Non-mechanical finish position variance (lower std = higher consistency)
        nm_positions = non_mech["pos_order"].dropna()
        pos_std = float(nm_positions.std(ddof=0)) if len(nm_positions) >= 3 else 6.0

        # Empirical Bayes shrinkage weights so 1-race entrants don't dominate rate metrics
        w_rate = n_starts / (n_starts + 14.0)
        w_long = n_starts / (n_starts + 20.0)

        # 1. Qualifying Pace raw score
        mean_rel_q = float(grp["rel_quali_score"].dropna().mean()) if grp["rel_quali_score"].notna().any() else 0.35
        pole_rate = poles / n_starts
        front_row_rate = front_rows / n_starts
        q_raw = w_rate * (0.52 * mean_rel_q + 0.30 * min(pole_rate / 0.35, 1.3) + 0.18 * min(front_row_rate / 0.55, 1.2)) + (
            1.0 - w_rate
        ) * 0.32
        raw_quali[dref_str] = q_raw

        # 2. Racecraft raw score (ceiling-adjusted grid-to-finish gain + mid/back recovery + points conversion)
        adj_gains = grp["adj_race_gain"].dropna()
        mean_adj_gain = float(adj_gains.mean()) if not adj_gains.empty else avg_grid_gain
        mid_back = grp[(grp["grid_num"] >= 5) & grp["grid_gain"].notna()]
        mid_back_gain = float(mid_back["grid_gain"].mean()) if len(mid_back) >= 3 else mean_adj_gain
        pts_rate = points_finishes / n_starts
        mean_rel_f = float(grp["rel_finish_score"].dropna().mean()) if grp["rel_finish_score"].notna().any() else 0.35
        gain_norm = float(np.clip((mean_adj_gain + 1.5) / 6.5, 0.0, 1.35))
        recovery_norm = float(np.clip((mid_back_gain + 1.0) / 8.0, 0.0, 1.35))
        rc_raw = w_rate * (0.30 * gain_norm + 0.22 * recovery_norm + 0.28 * mean_rel_f + 0.20 * pts_rate) + (
            1.0 - w_rate
        ) * 0.34
        raw_racecraft[dref_str] = rc_raw

        # 3. Consistency raw score (non-mechanical finish rate + low variance + points reliability)
        low_var_score = float(np.clip(1.0 - pos_std / 10.5, 0.0, 1.0))
        cons_raw = w_rate * (0.48 * non_mech_finish_rate + 0.30 * low_var_score + 0.22 * pts_rate) + (
            1.0 - w_rate
        ) * 0.38
        raw_consistency[dref_str] = cons_raw

        # 4. Peak Dominance raw score (win rate + podium conversion in top-5 + podium rate + titles)
        win_rate = wins / n_starts
        podium_rate = podiums / n_starts
        top5_to_pod = (podiums / top5s) if top5s >= 3 else (podium_rate * 1.1)
        fl_rate = fastest_laps / n_starts
        title_boost = min(championships / 5.0, 1.4)
        dom_raw = w_rate * (
            0.34 * min(win_rate / 0.30, 1.35)
            + 0.22 * min(podium_rate / 0.55, 1.25)
            + 0.18 * min(top5_to_pod, 1.0)
            + 0.08 * min(fl_rate / 0.20, 1.2)
            + 0.18 * title_boost
        ) + (1.0 - w_rate) * 0.18
        raw_dominance[dref_str] = dom_raw

        # 5. Longevity & Adaptability raw score (seasons + starts + multi-constructor points scoring)
        by_team_pts = grp.groupby("constructorRef")["is_points"].agg(["sum", "mean", "count"])
        teams_with_pts = int((by_team_pts["sum"] > 0).sum())
        teams_total = int(len(by_team_pts))
        mean_team_pts_rate = float(by_team_pts["mean"].mean()) if teams_total > 0 else 0.0
        seasons_term = math.log1p(seasons_active) / math.log1p(18.0)
        starts_term = math.log1p(n_starts) / math.log1p(300.0)
        adapt_term = min(teams_with_pts / 4.0, 1.25) * 0.55 + mean_team_pts_rate * 0.45
        lon_raw = 0.40 * seasons_term + 0.28 * starts_term + 0.32 * (w_long * adapt_term + (1.0 - w_long) * 0.20)
        raw_longevity[dref_str] = lon_raw

        # Constructor Lineage (chronological contiguous stints by constructorRef)
        # First map championship years to the driver's main constructor in that championship year
        champ_team_by_year: dict[int, str] = {}
        for cy in champ_years:
            yr_rows = grp[grp["year"] == cy]
            if not yr_rows.empty:
                top_cref = str(yr_rows["constructorRef"].value_counts().index[0])
                champ_team_by_year[cy] = top_cref

        lineage: list[dict[str, Any]] = []
        col_crefs = grp["constructorRef"].tolist()
        col_cnames = grp["constructor_name"].tolist()
        col_years = grp["year"].tolist()
        col_rounds = grp["round"].tolist()
        col_dates = grp["date"].tolist()
        col_rnames = grp["race_name"].tolist()
        col_wins = grp["is_win"].tolist()
        col_pods = grp["is_podium"].tolist()

        for raw_cref, raw_cname, yr_val, is_w, is_p in zip(col_crefs, col_cnames, col_years, col_wins, col_pods):
            cref = str(raw_cref) if pd.notna(raw_cref) else "unknown"
            cname = str(raw_cname) if pd.notna(raw_cname) else cref.title()
            yr = int(yr_val)
            win_inc = 1 if bool(is_w) else 0
            pod_inc = 1 if bool(is_p) else 0
            if lineage and lineage[-1]["constructor_ref"] == cref:
                st = lineage[-1]
                st["end_year"] = max(st["end_year"], yr)
                st["starts"] += 1
                st["wins"] += win_inc
                st["podiums"] += pod_inc
                st["_years"].add(yr)
            else:
                lineage.append(
                    {
                        "constructor_ref": cref,
                        "constructor_name": cname,
                        "color": _constructor_color(cref),
                        "start_year": yr,
                        "end_year": yr,
                        "starts": 1,
                        "wins": win_inc,
                        "podiums": pod_inc,
                        "_years": {yr},
                    }
                )

        # Merge split-season fragments if a driver raced A -> B -> A inside the same calendar year?
        # Keep chronological order; attach championship counts & years_label cleanly
        for st in lineage:
            st["years_label"] = (
                f"{st['start_year']}–{st['end_year']}" if st["start_year"] != st["end_year"] else str(st["start_year"])
            )
            st["championships"] = sum(
                1 for cy, cteam in champ_team_by_year.items() if cteam == st["constructor_ref"] and cy in st["_years"]
            )
            del st["_years"]

        # Primary constructor: most championships -> most wins -> most starts
        team_totals: dict[str, dict[str, Any]] = {}
        for st in lineage:
            cref = st["constructor_ref"]
            if cref not in team_totals:
                team_totals[cref] = {
                    "ref": cref,
                    "name": st["constructor_name"],
                    "color": st["color"],
                    "championships": 0,
                    "wins": 0,
                    "starts": 0,
                }
            team_totals[cref]["championships"] += st["championships"]
            team_totals[cref]["wins"] += st["wins"]
            team_totals[cref]["starts"] += st["starts"]

        primary_team = max(
            team_totals.values(),
            key=lambda t: (t["championships"], t["wins"], t["starts"]),
        )

        # Career Timeline milestones
        timeline: list[dict[str, Any]] = []
        # 1. Debut
        r0 = grp.iloc[0]
        r0_pos = f"P{int(r0['pos_order'])}" if bool(r0["is_classified"]) else str(r0["status_str"])
        r0_grid = f"P{int(r0['grid_num'])}" if int(r0["grid_num"]) >= 1 else "pit lane"
        timeline.append(
            {
                "year": int(r0["year"]),
                "date": str(r0["date"]) if pd.notna(r0["date"]) else f"{int(r0['year'])}-01-01",
                "round": int(r0["round"]),
                "race_name": str(r0["race_name"]),
                "category": "debut",
                "title": "Formula 1 Debut",
                "detail": f"Started {r0_grid} and finished {r0_pos} with {r0['constructor_name']}.",
                "constructor_name": str(r0["constructor_name"]),
            }
        )

        # 2. First Podium
        pod_rows = grp[grp["is_podium"]]
        first_pod_race_id: int | None = None
        if not pod_rows.empty:
            rp = pod_rows.iloc[0]
            first_pod_race_id = int(rp["raceId"])
            if first_pod_race_id != int(r0["raceId"]):
                timeline.append(
                    {
                        "year": int(rp["year"]),
                        "date": str(rp["date"]) if pd.notna(rp["date"]) else f"{int(rp['year'])}-06-01",
                        "round": int(rp["round"]),
                        "race_name": str(rp["race_name"]),
                        "category": "first_podium",
                        "title": f"Maiden F1 Podium (P{int(rp['pos_order'])})",
                        "detail": f"Finished P{int(rp['pos_order'])} from P{int(rp['grid_num']) if int(rp['grid_num']) >= 1 else '?'} for {rp['constructor_name']}.",
                        "constructor_name": str(rp["constructor_name"]),
                    }
                )
            else:
                timeline[0]["title"] = f"Formula 1 Debut & Maiden Podium (P{int(rp['pos_order'])})"

        # 3. First Win
        win_rows = grp[grp["is_win"]]
        if not win_rows.empty:
            rw = win_rows.iloc[0]
            if int(rw["raceId"]) != int(r0["raceId"]):
                timeline.append(
                    {
                        "year": int(rw["year"]),
                        "date": str(rw["date"]) if pd.notna(rw["date"]) else f"{int(rw['year'])}-06-01",
                        "round": int(rw["round"]),
                        "race_name": str(rw["race_name"]),
                        "category": "first_win",
                        "title": "Maiden Grand Prix Victory",
                        "detail": f"Won from grid P{int(rw['grid_num']) if int(rw['grid_num']) >= 1 else '?'} driving for {rw['constructor_name']}.",
                        "constructor_name": str(rw["constructor_name"]),
                    }
                )

        # 4. Team Transfers (first race of each subsequent constructor stint)
        prev_cref = str(col_crefs[0]) if pd.notna(col_crefs[0]) else "unknown"
        seen_transfer_keys: set[tuple[int, str]] = set()
        for raw_cref, raw_cname, yr_val, rnd_val, dt_val, rname_val in zip(
            col_crefs[1:], col_cnames[1:], col_years[1:], col_rounds[1:], col_dates[1:], col_rnames[1:]
        ):
            cref = str(raw_cref) if pd.notna(raw_cref) else "unknown"
            if cref != prev_cref:
                yr = int(yr_val)
                tkey = (yr, cref)
                if tkey not in seen_transfer_keys:
                    seen_transfer_keys.add(tkey)
                    cname = str(raw_cname) if pd.notna(raw_cname) else cref.title()
                    timeline.append(
                        {
                            "year": yr,
                            "date": str(dt_val) if pd.notna(dt_val) else f"{yr}-03-01",
                            "round": int(rnd_val),
                            "race_name": str(rname_val),
                            "category": "transfer",
                            "title": f"Joined {cname}",
                            "detail": f"Began constructor chapter with {cname} at the {rname_val}.",
                            "constructor_name": cname,
                        }
                    )
                prev_cref = cref

        # 5. World Championships
        for idx_c, cy in enumerate(champ_years, start=1):
            cmeta = champ_meta_by_driver_year[(dref_str, cy)]
            cteam_ref = champ_team_by_year.get(cy, primary_team["ref"])
            cteam_name = team_totals.get(cteam_ref, primary_team)["name"]
            suffix = "st" if idx_c == 1 else "nd" if idx_c == 2 else "rd" if idx_c == 3 else "th"
            timeline.append(
                {
                    "year": cy,
                    "date": cmeta["date"],
                    "round": cmeta["round"],
                    "race_name": cmeta["race_name"],
                    "category": "championship",
                    "title": f"{idx_c}{suffix} World Championship",
                    "detail": f"Secured {cy} title with {cteam_name} ({cmeta['wins']} wins, {cmeta['points']:g} pts).",
                    "constructor_name": cteam_name,
                }
            )

        # 6. Final / Latest Race
        if n_starts > 1:
            rl = grp.iloc[-1]
            rl_pos = f"P{int(rl['pos_order'])}" if bool(rl["is_classified"]) else str(rl["status_str"])
            is_active_2026 = int(rl["year"]) >= 2026
            timeline.append(
                {
                    "year": int(rl["year"]),
                    "date": str(rl["date"]) if pd.notna(rl["date"]) else f"{int(rl['year'])}-11-01",
                    "round": int(rl["round"]),
                    "race_name": str(rl["race_name"]),
                    "category": "final_race",
                    "title": "Latest Grand Prix Start (2026)" if is_active_2026 else "Final Grand Prix Start",
                    "detail": f"Classified {rl_pos} for {rl['constructor_name']} (career start #{n_starts}).",
                    "constructor_name": str(rl["constructor_name"]),
                }
            )

        # Sort timeline chronologically with logical tie-break order within the same race
        cat_order = {
            "debut": 0,
            "transfer": 1,
            "first_podium": 2,
            "first_win": 3,
            "milestone": 4,
            "championship": 5,
            "final_race": 6,
        }
        timeline.sort(key=lambda m: (m["year"], m["round"], cat_order.get(m["category"], 9)))

        raw_records[dref_str] = {
            "driver_ref": dref_str,
            "full_name": full_name,
            "forename": forename,
            "surname": surname,
            "code": code,
            "nationality": nationality,
            "dob": dob,
            "url": url,
            "permanent_number": perm_num,
            "display_number": display_num,
            "first_year": first_year,
            "last_year": last_year,
            "active_years": active_years,
            "seasons_active": seasons_active,
            "decades": decades,
            "championships": championships,
            "championship_years": champ_years,
            "wins": wins,
            "podiums": podiums,
            "pole_positions": poles,
            "fastest_laps": fastest_laps,
            "total_starts": n_starts,
            "total_points": total_points,
            "avg_grid_to_finish_gain": avg_grid_gain,
            "avg_qualifying_pos": avg_quali_pos,
            "avg_finish_pos": avg_finish_pos,
            "finish_rate_pct": round(finish_rate * 100.0, 1),
            "non_mech_finish_rate_pct": round(non_mech_finish_rate * 100.0, 1),
            "primary_constructor": primary_team["name"],
            "primary_constructor_ref": primary_team["ref"],
            "primary_color": primary_team["color"],
            "constructors_driven": list(dict.fromkeys(st["constructor_name"] for st in lineage)),
            "constructor_refs_driven": list(dict.fromkeys(st["constructor_ref"] for st in lineage)),
            "constructor_lineage": lineage,
            "career_timeline": timeline,
            "_teams_with_pts": teams_with_pts,
            "_non_mech_finish_rate": non_mech_finish_rate,
        }

    # Normalize 5 axes across all drivers in the archive
    norm_q = _normalize_to_100(raw_quali)
    norm_rc = _normalize_to_100(raw_racecraft)
    norm_cons = _normalize_to_100(raw_consistency)
    norm_dom = _normalize_to_100(raw_dominance)
    norm_lon = _normalize_to_100(raw_longevity)

    avg_q = round(float(np.mean(list(norm_q.values()))), 1)
    avg_rc = round(float(np.mean(list(norm_rc.values()))), 1)
    avg_cons = round(float(np.mean(list(norm_cons.values()))), 1)
    avg_dom = round(float(np.mean(list(norm_dom.values()))), 1)
    avg_lon = round(float(np.mean(list(norm_lon.values()))), 1)

    dossiers: dict[str, dict[str, Any]] = {}
    for dref_str, rec in raw_records.items():
        scores = {
            "qualifying_pace": norm_q[dref_str],
            "racecraft": norm_rc[dref_str],
            "consistency": norm_cons[dref_str],
            "peak_dominance": norm_dom[dref_str],
            "longevity_adaptability": norm_lon[dref_str],
        }
        overall = round(float(np.mean(list(scores.values()))), 1)
        strength_index = {
            **scores,
            "overall_index": overall,
            "axes": [
                {"axis": "Qualifying Pace", "score": scores["qualifying_pace"], "field_avg": avg_q},
                {"axis": "Racecraft", "score": scores["racecraft"], "field_avg": avg_rc},
                {"axis": "Consistency", "score": scores["consistency"], "field_avg": avg_cons},
                {"axis": "Peak Dominance", "score": scores["peak_dominance"], "field_avg": avg_dom},
                {"axis": "Longevity & Adaptability", "score": scores["longevity_adaptability"], "field_avg": avg_lon},
            ],
        }
        tactical = _build_tactical_profile(
            full_name=rec["full_name"],
            championships=rec["championships"],
            championship_years=rec["championship_years"],
            wins=rec["wins"],
            podiums=rec["podiums"],
            poles=rec["pole_positions"],
            total_starts=rec["total_starts"],
            seasons_active=rec["seasons_active"],
            decades=rec["decades"],
            avg_quali_pos=rec["avg_qualifying_pos"],
            avg_finish_pos=rec["avg_finish_pos"],
            avg_grid_gain=rec["avg_grid_to_finish_gain"],
            non_mech_finish_rate=rec["_non_mech_finish_rate"],
            constructors_count=len(rec["constructors_driven"]),
            points_constructors_count=rec["_teams_with_pts"],
            last_year=rec["last_year"],
            strength_scores=scores,
        )

        clean_rec = {k: v for k, v in rec.items() if not k.startswith("_")}
        clean_rec["strength_index"] = strength_index
        clean_rec["tactical_profile"] = tactical
        clean_rec["data_source"] = "kaggle_f1_1950_2026"
        dossiers[dref_str] = clean_rec

    # Compute filter metadata (most prominent constructors sorted by total appearances, plus all nationalities)
    ctor_counts: dict[str, int] = {}
    for d in dossiers.values():
        for st in d["constructor_lineage"]:
            ctor_counts[st["constructor_name"]] = ctor_counts.get(st["constructor_name"], 0) + st["starts"]
    top_constructors = [name for name, _ in sorted(ctor_counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    nationalities = sorted({d["nationality"] for d in dossiers.values() if d["nationality"]})
    decades = [dec for dec in ALL_DECADES if any(dec in d["decades"] for d in dossiers.values())]

    return {
        "data_source": "kaggle_f1_1950_2026",
        "dossiers": dossiers,
        "filters": {
            "decades": decades,
            "nationalities": nationalities,
            "constructors": top_constructors,
        },
    }


@lru_cache(maxsize=4)
def load_driver_archive(f1_dir_str: str | None = None) -> dict[str, Any]:
    """Load and cache the historical F1 driver archive (with offline CI fallback)."""
    f1_dir = Path(f1_dir_str) if f1_dir_str else DEFAULT_F1_DIR
    if _has_archive_csvs(f1_dir):
        try:
            archive = _build_archive_from_csvs(f1_dir)
            logger.info(
                "Loaded F1 driver archive (%d drivers) from %s",
                len(archive["dossiers"]),
                f1_dir,
            )
            return archive
        except Exception as exc:
            logger.warning("Failed to parse Kaggle F1 CSVs (%s); falling back to offline fixture.", exc)
    else:
        logger.warning("Kaggle F1 CSVs missing in %s; using offline CI driver fixture.", f1_dir)
    return _build_offline_fixture_archive()


def _to_summary(d: dict[str, Any]) -> dict[str, Any]:
    return {
        "driver_ref": d["driver_ref"],
        "full_name": d["full_name"],
        "forename": d["forename"],
        "surname": d["surname"],
        "code": d["code"],
        "nationality": d["nationality"],
        "permanent_number": d["permanent_number"],
        "display_number": d["display_number"],
        "first_year": d["first_year"],
        "last_year": d["last_year"],
        "active_years": d["active_years"],
        "seasons_active": d["seasons_active"],
        "decades": d["decades"],
        "championships": d["championships"],
        "championship_years": d["championship_years"],
        "wins": d["wins"],
        "podiums": d["podiums"],
        "pole_positions": d["pole_positions"],
        "fastest_laps": d["fastest_laps"],
        "total_starts": d["total_starts"],
        "avg_grid_to_finish_gain": d["avg_grid_to_finish_gain"],
        "primary_constructor": d["primary_constructor"],
        "primary_constructor_ref": d["primary_constructor_ref"],
        "primary_color": d["primary_color"],
        "constructors_driven": d["constructors_driven"],
        "overall_index": d["strength_index"]["overall_index"],
        "tactical_tags": d["tactical_profile"]["tags"],
    }


def query_drivers(
    decade: str | None = None,
    nationality: str | None = None,
    constructor: str | None = None,
    champions_only: bool = False,
    search: str | None = None,
    sort_by: str = "legacy",
    limit: int = 48,
    offset: int = 0,
    f1_dir: Path | None = None,
) -> dict[str, Any]:
    """Filter, sort, and paginate drivers from the 1950-2026 F1 archive."""
    archive = load_driver_archive(str(f1_dir) if f1_dir else None)
    items = list(archive["dossiers"].values())

    if decade and decade.lower() != "all":
        dec_norm = decade.strip().lower()
        items = [d for d in items if any(x.lower() == dec_norm for x in d["decades"])]

    if nationality and nationality.lower() != "all":
        nat_norm = nationality.strip().lower()
        items = [d for d in items if d["nationality"].lower() == nat_norm]

    if constructor and constructor.lower() != "all":
        ctor_norm = constructor.strip().lower()
        items = [
            d
            for d in items
            if any(c.lower() == ctor_norm for c in d["constructors_driven"])
            or any(c.lower() == ctor_norm for c in d["constructor_refs_driven"])
            or any(ctor_norm in c.lower() for c in d["constructors_driven"])
        ]

    if champions_only:
        items = [d for d in items if d["championships"] > 0]

    if search and search.strip():
        q = search.strip().lower()
        items = [
            d
            for d in items
            if q in d["full_name"].lower()
            or q in d["driver_ref"].lower()
            or (d["code"] and q in d["code"].lower())
            or q in d["nationality"].lower()
            or any(q in c.lower() for c in d["constructors_driven"])
        ]

    sort_key = (sort_by or "legacy").strip().lower()
    if sort_key == "wins":
        items.sort(key=lambda d: (-d["wins"], -d["championships"], -d["podiums"], d["full_name"]))
    elif sort_key == "starts":
        items.sort(key=lambda d: (-d["total_starts"], -d["wins"], d["full_name"]))
    elif sort_key == "championships":
        items.sort(key=lambda d: (-d["championships"], -d["wins"], -d["podiums"], d["full_name"]))
    elif sort_key == "name":
        items.sort(key=lambda d: (d["surname"].lower(), d["forename"].lower()))
    elif sort_key == "recent":
        items.sort(key=lambda d: (-d["last_year"], -d["championships"], -d["wins"], d["full_name"]))
    else:
        # Default "legacy": World Championships -> Wins -> Podiums -> Pole Positions -> Starts
        items.sort(
            key=lambda d: (
                -d["championships"],
                -d["wins"],
                -d["podiums"],
                -d["pole_positions"],
                -d["total_starts"],
                d["full_name"],
            )
        )

    total = len(items)
    page = items[offset : offset + limit]
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "data_source": archive["data_source"],
        "filters": archive["filters"],
        "drivers": [_to_summary(d) for d in page],
    }


def get_driver_dossier(driver_ref: str, f1_dir: Path | None = None) -> dict[str, Any] | None:
    """Return full Driver Portfolio Dossier by driver_ref (with clean fallback alias support)."""
    archive = load_driver_archive(str(f1_dir) if f1_dir else None)
    dossiers = archive["dossiers"]
    key = driver_ref.strip().lower()
    if key in dossiers:
        return dossiers[key]
    alias = FALLBACK_DRIVER_ALIASES.get(key)
    if alias and alias in dossiers:
        return dossiers[alias]
    return None
