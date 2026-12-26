"use client";

import { CommandCenterOverview } from "@/lib/api";

const AGENT_PIPELINE = [
  { name: "SENTINEL", role: "Telemetry Triage & Anomaly Monitoring" },
  { name: "CHRONOS", role: "Temporal Sequence & Attack Timeline" },
  { name: "ARGUS", role: "STIX/MISP/OpenCTI Enrichment & Campaigns" },
  { name: "ATHENA", role: "Incident Correlation & Root-Cause Synthesis" },
  { name: "SOPHIA", role: "Evidence Coverage, Counterevidence & Prompt-Injection Guard" },
  { name: "ORACLE", role: "Progression Forecasting & Tier 0–3 Blast Radius" },
  { name: "AEGIS", role: "Policy-Bounded Response Proposal (Never Bypasses PolicyEngine)" },
  { name: "MNEMOS", role: "Verification-Gated Episodic / Semantic / Procedural Memory" },
];

export function InvestigationCenter({ overview }: { overview: CommandCenterOverview }) {
  const incident = overview.recent_incidents[0];

  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-slate-800 bg-slatepanel/80 p-5">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-cybercyan">
          8-Agent LangGraph Cognitive Investigation Ecosystem
        </h2>
        <div className="mt-4 grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-4">
          {AGENT_PIPELINE.map((agent) => (
            <div
              key={agent.name}
              className="rounded-lg border border-slate-700/80 bg-obsidian/70 p-3"
            >
              <p className="font-mono text-xs font-bold text-cyan-300">{agent.name}</p>
              <p className="mt-1 text-xs text-slate-400">{agent.role}</p>
            </div>
          ))}
        </div>
      </div>

      {incident && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          <div className="rounded-xl border border-slate-800 bg-slatepanel/80 p-5">
            <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
              Attack Timeline — {incident.incident_id}
            </h3>
            <ol className="mt-4 space-y-3 border-l border-cyan-500/40 pl-4">
              {incident.attack_timeline.map((step, i) => (
                <li key={i} className="space-y-1">
                  <p className="font-mono text-xs text-cyan-300">
                    {step.timestamp} · {step.stage}
                  </p>
                  <p className="text-sm text-slate-200">{step.summary}</p>
                  <p className="font-mono text-[11px] text-slate-500">
                    Evidence IDs: {step.evidence_ids.join(", ")}
                  </p>
                </li>
              ))}
            </ol>
          </div>

          <div className="space-y-4 rounded-xl border border-slate-800 bg-slatepanel/80 p-5">
            <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
              Hypotheses vs. Explicit Counterevidence
            </h3>
            {incident.investigation_hypotheses.map((hyp) => (
              <div key={hyp.hypothesis_id} className="rounded-lg border border-slate-700 bg-obsidian/70 p-3">
                <div className="flex items-center justify-between">
                  <p className="text-sm font-medium text-white">{hyp.title}</p>
                  <span className="font-mono text-xs text-amber-300">
                    {(hyp.confidence * 100).toFixed(0)}%
                  </span>
                </div>
                <p className="mt-1 text-xs text-slate-400">{hyp.rationale}</p>
              </div>
            ))}
            <div className="rounded-lg border border-amber-500/30 bg-amber-950/20 p-3">
              <p className="text-xs font-semibold uppercase text-amber-300">Counterevidence & Caveats</p>
              <ul className="mt-1 list-disc space-y-1 pl-4 text-xs text-amber-100/90">
                {incident.counterevidence.map((c, idx) => (
                  <li key={idx}>{c}</li>
                ))}
              </ul>
            </div>
            <p className="font-mono text-[11px] text-slate-500 break-all">
              Evidence SHA-256: {incident.evidence_bundle_checksum}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
