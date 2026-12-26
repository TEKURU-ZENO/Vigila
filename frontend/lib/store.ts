"use client";

import { create } from "zustand";
import { CommandCenterOverview, CommandTab, DEMO_OVERVIEW } from "./api";

interface CommandCenterStore {
  activeTab: CommandTab;
  apiToken: string;
  liveConnected: boolean;
  overview: CommandCenterOverview;
  setActiveTab: (tab: CommandTab) => void;
  setApiToken: (token: string) => void;
  setOverview: (overview: CommandCenterOverview, live: boolean) => void;
  toggleLocalEmergencyStop: () => void;
  resolveLocalApproval: (actionId: string, approved: boolean) => void;
}

export const useCommandStore = create<CommandCenterStore>((set) => ({
  activeTab: "overview",
  apiToken: "",
  liveConnected: false,
  overview: DEMO_OVERVIEW,
  setActiveTab: (activeTab) => set({ activeTab }),
  setApiToken: (apiToken) => set({ apiToken }),
  setOverview: (overview, liveConnected) => set({ overview, liveConnected }),
  toggleLocalEmergencyStop: () =>
    set((state) => ({
      overview: {
        ...state.overview,
        emergency_stop_active: !state.overview.emergency_stop_active,
      },
    })),
  resolveLocalApproval: (actionId, approved) =>
    set((state) => ({
      overview: {
        ...state.overview,
        pending_approvals: state.overview.pending_approvals.filter(
          (t) => t.action_id !== actionId,
        ),
        metrics: {
          ...state.overview.metrics,
          pending_approvals: Math.max(0, state.overview.metrics.pending_approvals - 1),
        },
        recent_receipts: approved
          ? [
              {
                action_id: actionId,
                action_type: "APPROVED_CONTAINMENT",
                target_entity: "authorized-target",
                execution_status: "EXECUTED",
                verification_result: "PENDING",
                executed_at: new Date().toISOString(),
              },
              ...state.overview.recent_receipts,
            ]
          : state.overview.recent_receipts,
      },
    })),
}));
