"use client";

export type CommandTab =
  | "overview"
  | "graph"
  | "investigations"
  | "response"
  | "models"
  | "system";

export interface IncidentSummary {
  incident_id: string;
  severity: "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
  confidence: number;
  affected_assets: string[];
  related_users: string[];
  related_alerts: string[];
  attack_timeline: Array<{
    timestamp: string;
    stage: string;
    summary: string;
    evidence_ids: string[];
  }>;
  investigation_hypotheses: Array<{
    hypothesis_id: string;
    title: string;
    confidence: number;
    rationale: string;
    mitre_techniques: string[];
  }>;
  counterevidence: string[];
  recommended_actions: Array<{
    action: string;
    target: string;
    requires_approval: boolean;
    reason: string;
  }>;
  resolution_status: string;
  evidence_bundle_checksum: string;
}

export interface ApprovalTicketView {
  action_id: string;
  requires_high_tier_approver: boolean;
  status: string;
  plan: {
    incident_id: string;
    action_type: string;
    target_entity: string;
    target_asset_tier: string;
    confidence: number;
    ttl_seconds: number;
    rationale: string;
  };
}

export interface CommandCenterOverview {
  timestamp: string;
  threat_level: string;
  autonomy_mode: string;
  emergency_stop_active: boolean;
  metrics: {
    total_events: number;
    total_assets: number;
    total_detections: number;
    active_incidents: number;
    pending_approvals: number;
    graph_nodes: number;
    graph_edges: number;
    registered_models: number;
    audit_entries: number;
    episodic_memories: number;
  };
  recent_incidents: IncidentSummary[];
  pending_approvals: ApprovalTicketView[];
  recent_receipts: Array<{
    action_id: string;
    action_type: string;
    target_entity: string;
    execution_status: string;
    verification_result: string;
    executed_at: string;
  }>;
}

const API_BASE = process.env.NEXT_PUBLIC_VIGILIA_API_URL ?? "http://localhost:8000";

export async function fetchOverview(token: string): Promise<CommandCenterOverview> {
  const res = await fetch(`${API_BASE}/api/v1/command-center/overview`, {
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!res.ok) {
    throw new Error(`Overview fetch failed (${res.status})`);
  }
  return (await res.json()) as CommandCenterOverview;
}

export async function toggleEmergencyStop(
  token: string,
  active: boolean,
  reason: string,
): Promise<void> {
  const res = await fetch(`${API_BASE}/api/v1/config/emergency-stop`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ active, reason }),
  });
  if (!res.ok) {
    throw new Error(`Emergency stop toggle failed (${res.status})`);
  }
}

export async function decideApproval(
  token: string,
  actionId: string,
  approve: boolean,
  justification: string,
): Promise<void> {
  const res = await fetch(`${API_BASE}/api/v1/response/approvals/${actionId}`, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${token}`,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ approve, justification }),
  });
  if (!res.ok) {
    throw new Error(`Approval decision failed (${res.status})`);
  }
}

export const DEMO_OVERVIEW: CommandCenterOverview = {
  timestamp: "2026-12-26T04:05:00Z",
  threat_level: "ELEVATED",
  autonomy_mode: "MINIMUM",
  emergency_stop_active: false,
  metrics: {
    total_events: 14820,
    total_assets: 42,
    total_detections: 19,
    active_incidents: 1,
    pending_approvals: 1,
    graph_nodes: 38,
    graph_edges: 94,
    registered_models: 6,
    audit_entries: 128,
    episodic_memories: 4,
  },
  recent_incidents: [
    {
      incident_id: "inc_nocturne_001",
      severity: "CRITICAL",
      confidence: 0.91,
      affected_assets: ["endpoint:endpoint_a", "ip:198.51.100.77"],
      related_users: ["user:user_jdoe"],
      related_alerts: ["det_flow_901", "det_dns_902", "det_auth_903"],
      attack_timeline: [
        {
          timestamp: "2026-12-26T04:00:00Z",
          stage: "TELEMETRY:NETWORK",
          summary: "High-rate outbound flow endpoint_A -> 198.51.100.77 (TCP/443)",
          evidence_ids: ["evt_001"],
        },
        {
          timestamp: "2026-12-26T04:00:15Z",
          stage: "DETECTION:BOTNET",
          summary: "High-entropy C2 DNS query xj9q2z8k4m7p.c2.example matched STIX IOC",
          evidence_ids: ["det_dns_902", "evt_002"],
        },
        {
          timestamp: "2026-12-26T04:00:30Z",
          stage: "DETECTION:BRUTEFORCE",
          summary: "Repeated SSH authentication failures by user_jdoe targeting endpoint_A",
          evidence_ids: ["det_auth_903", "evt_003"],
        },
      ],
      investigation_hypotheses: [
        {
          hypothesis_id: "hyp_primary_01",
          title: "Multi-stage intrusion progression originating near 'endpoint_A'",
          confidence: 0.91,
          rationale:
            "3 correlated alerts across BOTNET & BRUTEFORCE linked by TemporalCyberGraph & Operation Nocturne STIX IOC.",
          mitre_techniques: ["T1071", "T1110"],
        },
        {
          hypothesis_id: "hyp_benign_alt",
          title: "Benign administrative activity or scheduled scanner",
          confidence: 0.14,
          rationale: "Always evaluated as counter-hypothesis before destructive containment.",
          mitre_techniques: [],
        },
      ],
      counterevidence: [
        "External IOC match alone is never sufficient for containment; verify process tree on endpoint_A.",
      ],
      recommended_actions: [
        {
          action: "RATE_LIMIT",
          target: "endpoint_A",
          requires_approval: true,
          reason: "Multi-signal correlated CRITICAL incident; bounded TTL=900s containment.",
        },
      ],
      resolution_status: "INVESTIGATING",
      evidence_bundle_checksum:
        "a7f4e9b2c1d83044f5e9a1c3b7d20819e4a1f9c8d2b6a3e7f1c0d9b8a7e6f5c4",
    },
  ],
  pending_approvals: [
    {
      action_id: "act_demo_tier0_gate",
      requires_high_tier_approver: true,
      status: "PENDING",
      plan: {
        incident_id: "inc_nocturne_001",
        action_type: "ISOLATE_ENDPOINT",
        target_entity: "dc-01",
        target_asset_tier: "TIER_0",
        confidence: 0.91,
        ttl_seconds: 600,
        rationale: "INV-02 hard gate: Tier 0 isolation mandates INCIDENT_COMMANDER or SECURITY_ADMIN approval.",
      },
    },
  ],
  recent_receipts: [
    {
      action_id: "act_lab_001",
      action_type: "INCREASE_MONITORING",
      target_entity: "endpoint_A",
      execution_status: "EXECUTED",
      verification_result: "VERIFIED_EFFECTIVE",
      executed_at: "2026-12-26T04:01:10Z",
    },
  ],
};
