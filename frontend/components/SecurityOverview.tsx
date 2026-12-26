"use client";

import { CommandCenterOverview } from "@/lib/api";

export function SecurityOverview({ overview }: { overview: CommandCenterOverview }) {
  const cards = [
    { label: "Threat Level", value: overview.threat_level, accent: "text-cyberamber" },
    { label: "Active Incidents", value: String(overview.metrics.active_incidents), accent: "text-cybercrimson" },
    { label: "Pending Approvals", value: String(overview.metrics.pending_approvals), accent: "text-cybercyan" },
    { label: "Graph Entities / Edges", value: `${overview.metrics.graph_nodes} / ${overview.metrics.graph_edges}`, accent: "text-cyberemerald" },
    { label: "Telemetry Events", value: overview.metrics.total_events.toLocaleString(), accent: "text-slate-100" },
    { label: "Verified Audit Entries", value: String(overview.metrics.audit_entries), accent: "text-cyberemerald" },
  ];

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
        {cards.map((card) => (
          <div
            key={card.label}
            className="rounded-xl border border-slate-800 bg-slatepanel/80 p-5 shadow-lg"
          >
            <p className="text-xs uppercase tracking-wider text-slate-400">{card.label}</p>
            <p className={`mt-2 text-2xl font-semibold ${card.accent}`}>{card.value}</p>
          </div>
        ))}
      </div>

      <div className="rounded-xl border border-slate-800 bg-slatepanel/80 p-5">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-cybercyan">
          Cognitive Defense Loop Status
        </h2>
        <div className="mt-4 flex flex-wrap items-center gap-2 text-xs">
          {[
            "Observe",
            "Understand",
            "Correlate",
            "Investigate",
            "Predict",
            "Decide",
            "Defend",
            "Verify",
            "Learn",
          ].map((stage, idx) => (
            <div key={stage} className="flex items-center gap-2">
              <span className="rounded-md border border-cyan-500/40 bg-cyan-950/50 px-3 py-1.5 font-medium text-cyan-200">
                {stage}
              </span>
              {idx < 8 && <span className="text-slate-500">→</span>}
            </div>
          ))}
        </div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slatepanel/80 p-5">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
          Active Correlated Incidents
        </h2>
        <div className="mt-3 space-y-3">
          {overview.recent_incidents.map((inc) => (
            <div
              key={inc.incident_id}
              className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-slate-700/80 bg-obsidian/70 p-4"
            >
              <div>
                <p className="font-mono text-sm font-semibold text-white">{inc.incident_id}</p>
                <p className="text-xs text-slate-400">
                  Assets: {inc.affected_assets.join(", ")} · Alerts: {inc.related_alerts.length}
                </p>
              </div>
              <div className="flex items-center gap-3">
                <span className="rounded bg-rose-500/20 px-2.5 py-1 text-xs font-semibold text-rose-300">
                  {inc.severity}
                </span>
                <span className="font-mono text-xs text-cyan-300">
                  conf {(inc.confidence * 100).toFixed(0)}%
                </span>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
