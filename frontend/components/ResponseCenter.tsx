"use client";

import { CommandCenterOverview } from "@/lib/api";

interface Props {
  overview: CommandCenterOverview;
  onToggleEmergencyStop: () => void;
  onDecideApproval: (actionId: string, approve: boolean) => void;
}

export function ResponseCenter({
  overview,
  onToggleEmergencyStop,
  onDecideApproval,
}: Props) {
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-xl border border-rose-500/40 bg-rose-950/20 p-5">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-rose-300">
            Global Safety Invariant Control (INV-01 / INV-04)
          </p>
          <p className="mt-1 text-sm text-slate-200">
            Active Autonomy Mode:{" "}
            <span className="font-mono font-semibold text-cyan-300">
              {overview.autonomy_mode}
            </span>{" "}
            · Emergency Stop:{" "}
            <span className="font-mono font-semibold text-rose-300">
              {overview.emergency_stop_active ? "ENGAGED (HALTED)" : "DISENGAGED"}
            </span>{" "}
            · Adapter Maturity:{" "}
            <span className="font-mono font-semibold text-amber-300">ISOLATED_LAB</span>
          </p>
        </div>
        <button
          type="button"
          onClick={onToggleEmergencyStop}
          className={`rounded-lg px-4 py-2 text-xs font-bold uppercase tracking-wider transition ${
            overview.emergency_stop_active
              ? "bg-emerald-600 text-white hover:bg-emerald-500"
              : "bg-rose-600 text-white hover:bg-rose-500"
          }`}
        >
          {overview.emergency_stop_active ? "Release Emergency Stop" : "Engage Emergency Stop"}
        </button>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slatepanel/80 p-5">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-cybercyan">
          Pending Human-in-the-Loop Approvals (HITL)
        </h2>
        {overview.pending_approvals.length === 0 ? (
          <p className="mt-3 text-xs text-slate-400">No pending approval tickets.</p>
        ) : (
          <div className="mt-4 space-y-3">
            {overview.pending_approvals.map((ticket) => (
              <div
                key={ticket.action_id}
                className="flex flex-wrap items-center justify-between gap-4 rounded-lg border border-slate-700 bg-obsidian/80 p-4"
              >
                <div className="space-y-1">
                  <p className="font-mono text-sm font-semibold text-white">
                    {ticket.plan.action_type} → {ticket.plan.target_entity} (
                    {ticket.plan.target_asset_tier})
                  </p>
                  <p className="text-xs text-slate-400">{ticket.plan.rationale}</p>
                  <p className="font-mono text-[11px] text-amber-300">
                    TTL: {ticket.plan.ttl_seconds}s · High-Tier Approver Required:{" "}
                    {ticket.requires_high_tier_approver ? "YES" : "NO"}
                  </p>
                </div>
                <div className="flex gap-2">
                  <button
                    type="button"
                    onClick={() => onDecideApproval(ticket.action_id, true)}
                    className="rounded-md bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500"
                  >
                    Approve & Execute
                  </button>
                  <button
                    type="button"
                    onClick={() => onDecideApproval(ticket.action_id, false)}
                    className="rounded-md border border-slate-600 px-3 py-1.5 text-xs font-semibold text-slate-300 hover:bg-slate-800"
                  >
                    Reject
                  </button>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div className="rounded-xl border border-slate-800 bg-slatepanel/80 p-5">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-300">
          Execution Receipts & Post-Action Verification
        </h2>
        <div className="mt-3 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2">Action ID</th>
                <th className="py-2">Action</th>
                <th className="py-2">Target</th>
                <th className="py-2">Execution</th>
                <th className="py-2">Verification</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {overview.recent_receipts.map((r) => (
                <tr key={r.action_id}>
                  <td className="py-2 font-mono text-slate-300">{r.action_id}</td>
                  <td className="py-2 font-mono text-cyan-300">{r.action_type}</td>
                  <td className="py-2">{r.target_entity}</td>
                  <td className="py-2">{r.execution_status}</td>
                  <td className="py-2 font-mono text-emerald-300">{r.verification_result}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
