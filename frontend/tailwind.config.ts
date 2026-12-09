import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      colors: {
        obsidian: "#0B0D10",
        "archive-black": "#0A0A0C",
        carbon: "#11141D",
        "telemetry-slate": "#151921",
        "carbon-light": "#181C28",
        "pit-border": "#262C3D",
        "f1-red": "#E10600",
        "f1-red-bright": "#FF1E17",
        "champ-gold": "#D4AF37",
        "champ-gold-soft": "#F3D97C",
        "tyre-soft": "#FF2E2E",
        "tyre-medium": "#FFD600",
        "tyre-hard": "#F3F4F6",
        "tyre-inter": "#22C55E",
        "tyre-wet": "#3B82F6",
      },
      fontFamily: {
        sans: ["var(--font-inter)", "system-ui", "sans-serif"],
        mono: ["var(--font-jetbrains)", "ui-monospace", "monospace"],
      },
    },
  },
  plugins: [],
};

export default config;
