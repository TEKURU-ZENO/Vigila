import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./app/**/*.{ts,tsx}", "./components/**/*.{ts,tsx}"],
  theme: {
    extend: {
      colors: {
        obsidian: "#070b14",
        slatepanel: "#0f172a",
        cybercyan: "#22d3ee",
        cyberamber: "#f59e0b",
        cybercrimson: "#f43f5e",
        cyberemerald: "#10b981",
      },
    },
  },
  plugins: [],
};

export default config;
