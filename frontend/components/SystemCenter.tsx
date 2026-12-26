"use client";

import { CommandCenterOverview } from "@/lib/api";

export function SystemCenter({ overview }: { overview: CommandCenterOverview }) {
  const services = [
    { name: "FastAPI Control Plane", status: "HEALTHY", detail: "/health/ready · Prometheus /metrics" },
    { name: "PostgreSQL + Hash-Chained Audit", status: "VERIFIED", detail: `${overview.metrics.audit_entries} immutable entries` },
    { name: "Apache Kafka (KRaft)", status: "STREAMING", detail: "9 canonical topics + 9 DLQ topics" },
    { name: "Redis State & Deduplication", status: "ONLINE", detail: "Fail-closed Emergency Stop guard" },
    { name: "Neo4j / TemporalCyberGraph", status: "ACTIVE", detail: `${overview.metrics.graph_nodes} entities · ${overview.metrics.graph_edges} edges` },
    { name: "Elasticsearch Evidence Index", status: "ONLINE", detail: "Immutable event_id provenance" },
  ];

  return (
    <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
      {services.map((svc) => (
        <div
          key={svc.name}
          className="rounded-xl border border-slate-800 bg-slatepanel/80 p-5"
        >
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white">{svc.name}</h3>
            <span className="rounded bg-emerald-500/20 px-2 py-0.5 font-mono text-[11px] text-emerald-300">
              {svc.status}
            </span>
          </div>
          <p className="mt-2 text-xs text-slate-400">{svc.detail}</p>
        </div>
      ))}
    </div>
  );
}
