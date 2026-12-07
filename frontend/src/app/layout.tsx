import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import { Navbar } from "@/components/Navbar";
import "./globals.css";

const inter = Inter({ subsets: ["latin"], variable: "--font-inter" });
const jetbrains = JetBrains_Mono({ subsets: ["latin"], variable: "--font-jetbrains" });

export const metadata: Metadata = {
  title: "F1 Pit Strategist — AI Telemetry & MaskablePPO Strategy Wall",
  description:
    "Full-stack Formula 1 pit strategy optimizer powered by LightGBM/XGBoost tyre degradation, calibrated Safety Car models, MaskablePPO reinforcement learning, and Constructors' Monte Carlo simulations.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className={`${inter.variable} ${jetbrains.variable} dark`}>
      <body className="font-sans antialiased selection:bg-f1-red/40 selection:text-white">
        <Navbar />
        <main className="mx-auto max-w-7xl px-4 pb-16 pt-6 sm:px-6 lg:px-8">{children}</main>
      </body>
    </html>
  );
}
