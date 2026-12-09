"use client";

interface DriverHelmetSvgProps {
  primaryColor: string;
  isChampion?: boolean;
  code?: string | null;
  number?: number | null;
  className?: string;
}

export function DriverHelmetSvg({
  primaryColor,
  isChampion = false,
  code,
  number,
  className = "h-28 w-28",
}: DriverHelmetSvgProps) {
  const accent = primaryColor || "#E10600";
  const trimColor = isChampion ? "#D4AF37" : "#F3F4F6";
  const badgeText = number != null ? `#${number}` : code || "F1";
  const gradId = `helmet-shell-${(code || "drv").replace(/[^a-zA-Z0-9]/g, "")}-${number ?? "0"}`;
  const visorId = `helmet-visor-${(code || "drv").replace(/[^a-zA-Z0-9]/g, "")}-${number ?? "0"}`;

  return (
    <svg
      viewBox="0 0 220 180"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      className={className}
      role="img"
      aria-label={`Racing helmet livery ${code || ""}`}
    >
      <defs>
        <linearGradient id={gradId} x1="25" y1="20" x2="185" y2="155" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#1E2430" />
          <stop offset="55%" stopColor="#11151E" />
          <stop offset="100%" stopColor="#090B10" />
        </linearGradient>
        <linearGradient id={visorId} x1="95" y1="62" x2="195" y2="108" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#05070B" />
          <stop offset="45%" stopColor="#1A2233" />
          <stop offset="100%" stopColor="#070A10" />
        </linearGradient>
      </defs>

      {/* Subtle ambient glow behind helmet */}
      <ellipse cx="110" cy="156" rx="72" ry="10" fill={accent} fillOpacity="0.18" />

      {/* Rear aero spoiler wing */}
      <path
        d="M22 92 L46 68 L54 78 L34 104 Z"
        fill={accent}
        stroke={trimColor}
        strokeWidth="1.5"
        strokeOpacity="0.65"
      />

      {/* Main carbon helmet shell */}
      <path
        d="M44 128 C34 106, 36 62, 62 39 C86 18, 134 16, 164 38 C184 53, 194 74, 196 102 C197 118, 192 134, 178 144 C156 156, 108 158, 72 152 C56 149, 48 139, 44 128 Z"
        fill={`url(#${gradId})`}
        stroke={isChampion ? "#D4AF37" : "#2D3548"}
        strokeWidth="2.5"
      />

      {/* Primary constructor speed stripes across crown */}
      <path
        d="M52 56 C78 30, 128 24, 166 44 L156 58 C124 41, 84 44, 58 68 Z"
        fill={accent}
      />
      <path
        d="M43 82 C66 64, 96 58, 128 60 L118 71 C92 70, 68 76, 46 94 Z"
        fill={accent}
        fillOpacity="0.72"
      />

      {/* Champion metallic gold / crisp racing pinstripe */}
      <path
        d="M56 51 C82 28, 128 22, 164 41"
        stroke={trimColor}
        strokeWidth="2.4"
        strokeLinecap="round"
      />

      {/* Smoked F1 visor aperture */}
      <path
        d="M104 66 C134 62, 170 67, 192 84 C194 94, 193 106, 188 114 C162 118, 130 116, 104 106 C98 94, 98 78, 104 66 Z"
        fill={`url(#${visorId})`}
        stroke={accent}
        strokeWidth="2.2"
      />

      {/* Visor top zylon strip */}
      <path
        d="M106 67 C134 63, 168 68, 190 83 L189 90 C166 76, 134 72, 105 75 Z"
        fill={accent}
        fillOpacity="0.9"
      />

      {/* Visor specular glass reflection */}
      <path
        d="M118 82 L144 79 L132 104 L112 100 Z"
        fill="#FFFFFF"
        fillOpacity="0.14"
      />
      <path
        d="M152 82 L166 84 L158 106 L146 105 Z"
        fill="#FFFFFF"
        fillOpacity="0.08"
      />

      {/* Side pivot mechanism */}
      <circle cx="101" cy="91" r="7" fill="#151921" stroke={trimColor} strokeWidth="1.8" />
      <circle cx="101" cy="91" r="2.6" fill={accent} />

      {/* Chin guard vent & lower livery accent */}
      <path
        d="M52 126 C78 136, 128 140, 180 132 C173 142, 152 149, 118 151 C85 153, 62 146, 52 126 Z"
        fill={accent}
        fillOpacity="0.88"
      />
      <rect x="148" y="122" width="22" height="5" rx="2.5" fill="#0B0D10" fillOpacity="0.85" />

      {/* Etched number / code plate on side cheek */}
      <text
        x="72"
        y="117"
        fill={trimColor}
        fontSize="15"
        fontWeight="800"
        fontFamily="var(--font-jetbrains), monospace"
        letterSpacing="0.06em"
      >
        {badgeText}
      </text>
    </svg>
  );
}
