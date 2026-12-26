"use client";

import { useState } from "react";

interface GraphNodeView {
  id: string;
  label: string;
  type: "User" | "Endpoint" | "Domain" | "IPAddress" | "ThreatIntel" | "Alert";
  risk: number;
  x: number;
  y: number;
}

const DEMO_NODES: GraphNodeView[] = [
  { id: "user_jdoe", label: "user_jdoe", type: "User", risk: 0.78, x: 90, y: 150 },
  { id: "endpoint_A", label: "endpoint_A", type: "Endpoint", risk: 0.91, x: 280, y: 150 },
  { id: "c2_domain", label: "xj9q2z8k4m7p.c2.example", type: "Domain", risk: 0.92, x: 500, y: 80 },
  { id: "c2_ip", label: "198.51.100.77", type: "IPAddress", risk: 0.88, x: 500, y: 220 },
  { id: "stix_ioc", label: "STIX: Operation Nocturne", type: "ThreatIntel", risk: 0.95, x: 700, y: 150 },
];

const DEMO_EDGES = [
  { from: "user_jdoe", to: "endpoint_A", label: "AUTHENTICATED_TO (FAIL)" },
  { from: "endpoint_A", to: "c2_domain", label: "RESOLVED_TO" },
  { from: "endpoint_A", to: "c2_ip", label: "CONNECTED_TO (TCP/443)" },
  { from: "c2_domain", to: "stix_ioc", label: "ASSOCIATED_WITH" },
  { from: "c2_ip", to: "stix_ioc", label: "ASSOCIATED_WITH" },
];

export function ThreatGraphExplorer() {
  const [selected, setSelected] = useState<GraphNodeView>(DEMO_NODES[1]);
  const nodeMap = new Map(DEMO_NODES.map((n) => [n.id, n]));

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-3">
      <div className="rounded-xl border border-slate-800 bg-slatepanel/80 p-5 lg:col-span-2">
        <div className="mb-3 flex items-center justify-between">
          <h2 className="text-sm font-semibold uppercase tracking-wider text-cybercyan">
            Temporal Cyber Graph Explorer (TGN + Neo4j)
          </h2>
          <span className="text-xs text-slate-400">Click any entity to inspect temporal evidence</span>
        </div>
        <svg viewBox="0 0 800 310" className="w-full rounded-lg border border-slate-800 bg-obsidian">
          {DEMO_EDGES.map((e) => {
            const a = nodeMap.get(e.from);
            const b = nodeMap.get(e.to);
            if (!a || !b) return null;
            return (
              <g key={`${e.from}-${e.to}`}>
                <line x1={a.x} y1={a.y} x2={b.x} y2={b.y} stroke="#334155" strokeWidth={2} />
                <text
                  x={(a.x + b.x) / 2}
                  y={(a.y + b.y) / 2 - 6}
                  fill="#94a3b8"
                  fontSize="10"
                  textAnchor="middle"
                >
                  {e.label}
                </text>
              </g>
            );
          })}
          {DEMO_NODES.map((node) => {
            const isSel = selected.id === node.id;
            const fill =
              node.risk >= 0.9 ? "#f43f5e" : node.risk >= 0.75 ? "#f59e0b" : "#22d3ee";
            return (
              <g
                key={node.id}
                onClick={() => setSelected(node)}
                className="cursor-pointer"
              >
                <circle
                  cx={node.x}
                  cy={node.y}
                  r={isSel ? 24 : 19}
                  fill={fill}
                  fillOpacity={0.22}
                  stroke={fill}
                  strokeWidth={isSel ? 3 : 2}
                />
                <text x={node.x} y={node.y + 38} fill="#e2e8f0" fontSize="11" textAnchor="middle">
                  {node.label}
                </text>
              </g>
            );
          })}
        </svg>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slatepanel/80 p-5">
        <h3 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
          Selected Entity Telemetry
        </h3>
        <dl className="mt-4 space-y-3 text-sm">
          <div>
            <dt className="text-xs text-slate-400">Canonical Entity</dt>
            <dd className="font-mono text-white">{selected.label}</dd>
          </div>
          <div>
            <dt className="text-xs text-slate-400">Ontology Node Type</dt>
            <dd className="text-cyan-300">{selected.type}</dd>
          </div>
          <div>
            <dt className="text-xs text-slate-400">TGN Risk Estimate</dt>
            <dd className="font-mono text-rose-300">{(selected.risk * 100).toFixed(1)}%</dd>
          </div>
          <div>
            <dt className="text-xs text-slate-400">Provenance Contract</dt>
            <dd className="text-xs text-slate-300">
              All edges retain UTC first_observed, last_observed, source_event_ids[], and confidence.
            </dd>
          </div>
        </dl>
      </div>
    </div>
  );
}
