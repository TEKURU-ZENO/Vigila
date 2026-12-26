import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "VIGILIA — Autonomous Cyber Defense Command Center",
  description:
    "Vigilant Intelligence for Graph-Based Intrusion Learning, Investigation, and Action",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en" className="dark">
      <body className="min-h-screen bg-obsidian text-slate-100 antialiased">{children}</body>
    </html>
  );
}
