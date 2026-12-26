"use client";

import { useState } from "react";
import { CommandTab, decideApproval, fetchOverview, toggleEmergencyStop } from "@/lib/api";
import { useCommandStore } from "@/lib/store";
import { InvestigationCenter } from "@/components/InvestigationCenter";
import { ModelCenter } from "@/components/ModelCenter";
import { ResponseCenter } from "@/components/ResponseCenter";
import { SecurityOverview } from "@/components/SecurityOverview";
import { SystemCenter } from "@/components/SystemCenter";
import { ThreatGraphExplorer } from "@/components/ThreatGraphExplorer";

const NAV_ITEMS: Array<{ id: CommandTab; label: string }> = [
  { id: "overview", label: "1. Security Overview" },
  { id: "graph", label: "2. Threat Graph" },
  { id: "investigations", label: "3. Investigation & Agents" },
  { id: "response", label: "4. Response Command" },
  { id: "models", label: "5. AI & Model Center" },
  { id: "system", label: "6. System & Audit" },
];

export default function VigiliaCommandCenterPage() {
  const {
    activeTab,
    apiToken,
    liveConnected,
    overview,
    setActiveTab,
    setApiToken,
    setOverview,
    toggleLocalEmergencyStop,
    resolveLocalApproval,
  } = useCommandStore();
  const [syncMessage, setSyncMessage] = useState<string>("Demo telemetry active");

  async function handleConnectLive() {
    if (!apiToken.trim()) {
      setSyncMessage("Enter a JWT Bearer token to connect to live FastAPI backend.");
      return;
    }
    try {
      const liveData = await fetchOverview(apiToken.trim());
      setOverview(liveData, true);
      setSyncMessage("Connected to live VIGILIA API");
    } catch (err) {
      setSyncMessage(err instanceof Error ? err.message : "Connection failed");
    }
  }

  async function handleEmergencyStop() {
    if (liveConnected && apiToken) {
      try {
        await toggleEmergencyStop(
          apiToken,
          !overview.emergency_stop_active,
          "Operator triggered via Command Center",
        );
        const refreshed = await fetchOverview(apiToken);
        setOverview(refreshed, true);
        return;
      } catch (err) {
        setSyncMessage(err instanceof Error ? err.message : "Emergency stop failed");
      }
    }
    toggleLocalEmergencyStop();
  }

  async function handleApproval(actionId: string, approve: boolean) {
    if (liveConnected && apiToken) {
      try {
        await decideApproval(apiToken, actionId, approve, "Reviewed via Command Center");
        const refreshed = await fetchOverview(apiToken);
        setOverview(refreshed, true);
        return;
      } catch (err) {
        setSyncMessage(err instanceof Error ? err.message : "Approval failed");
      }
    }
    resolveLocalApproval(actionId, approve);
  }

  return (
    <div className="min-h-screen bg-obsidian text-slate-100">
      <header className="border-b border-slate-800 bg-slatepanel/90 px-6 py-4 backdrop-blur">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-lg font-bold tracking-widest text-cybercyan">VIGILIA</h1>
              <span
                className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] font-bold uppercase tracking-wider ${
                  liveConnected
                    ? "border border-emerald-500/50 bg-emerald-950/60 text-emerald-300"
                    : "border border-amber-500/50 bg-amber-950/60 text-amber-300"
                }`}
              >
                {liveConnected ? "LIVE API" : "DEMO MODE (OFFLINE FIXTURES)"}
              </span>
            </div>
            <p className="text-xs text-slate-400">
              Autonomous Cyber Defense Intelligence · Command Center v2.0 · Execution Maturity: ISOLATED_LAB
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <input
              type="password"
              value={apiToken}
              onChange={(e) => setApiToken(e.target.value)}
              placeholder="Optional JWT Bearer Token"
              className="rounded-md border border-slate-700 bg-obsidian px-3 py-1.5 text-xs text-slate-200 placeholder:text-slate-500"
            />
            <button
              type="button"
              onClick={handleConnectLive}
              className="rounded-md bg-cyan-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-cyan-500"
            >
              Sync Live API
            </button>
            <span className="font-mono text-[11px] text-slate-400">{syncMessage}</span>
          </div>
        </div>
      </header>

      <nav className="border-b border-slate-800 bg-obsidian/90 px-6">
        <div className="mx-auto flex max-w-7xl flex-wrap gap-1 py-2">
          {NAV_ITEMS.map((item) => {
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`rounded-md px-3 py-2 text-xs font-medium transition ${
                  active
                    ? "bg-cyan-500/20 text-cybercyan"
                    : "text-slate-400 hover:bg-slate-800/70 hover:text-slate-200"
                }`}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </nav>

      <main className="mx-auto max-w-7xl px-6 py-6">
        <div
          role="status"
          className="mb-5 rounded-lg border border-slate-700/80 bg-slatepanel/70 px-4 py-2.5 text-[11px] text-slate-300"
        >
          <span className="font-semibold text-amber-300">Epistemic &amp; Safety Notice:</span>{" "}
          {liveConnected
            ? "Connected to authenticated FastAPI backend. "
            : "Displaying local DEMO fixtures — metrics do not reflect live network state. "}
          AI detections and RL recommendations carry measured cross-domain uncertainty and require
          independent telemetry verification before learning or Tier 0/1 containment.
        </div>
        {activeTab === "overview" && <SecurityOverview overview={overview} />}
        {activeTab === "graph" && <ThreatGraphExplorer />}
        {activeTab === "investigations" && <InvestigationCenter overview={overview} />}
        {activeTab === "response" && (
          <ResponseCenter
            overview={overview}
            onToggleEmergencyStop={handleEmergencyStop}
            onDecideApproval={handleApproval}
          />
        )}
        {activeTab === "models" && <ModelCenter />}
        {activeTab === "system" && <SystemCenter overview={overview} />}
      </main>
    </div>
  );
}
