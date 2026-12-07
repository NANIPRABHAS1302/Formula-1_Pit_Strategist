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
        obsidian: "#090B10",
        carbon: "#11141D",
        "carbon-light": "#181C28",
        "pit-border": "#262C3D",
        "f1-red": "#E10600",
        "f1-red-bright": "#FF1E17",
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
