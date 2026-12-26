"use client";

const BENCHMARK_ROWS = [
  { model: "Random Forest", regime: "In-Dist Temporal", prAuc: "1.000", fpr: "0.017", ece: "0.057" },
  { model: "XGBoost", regime: "In-Dist Temporal", prAuc: "1.000", fpr: "0.050", ece: "0.055" },
  { model: "LightGBM / HGB", regime: "Cross-Dataset (UNSW)", prAuc: "0.991", fpr: "0.016", ece: "0.130" },
  { model: "Temporal Transformer", regime: "In-Dist Sequence", prAuc: "0.985", fpr: "0.089", ece: "0.066" },
  { model: "Temporal GNN (TGN)", regime: "Phase 6 Multi-Stage", prAuc: "Graph-Guided", fpr: "Ablated", ece: "Calibrated" },
  { model: "DQN + Policy Shield", regime: "Digital Twin (Seen)", prAuc: "Reward +18.78", fpr: "0.0 FP", ece: "0 Violations" },
];

export function ModelCenter() {
  return (
    <div className="space-y-6">
      <div className="rounded-xl border border-slate-800 bg-slatepanel/80 p-5">
        <h2 className="text-sm font-semibold uppercase tracking-wider text-cybercyan">
          AI Intelligence, Benchmarks & Drift Governance (INV-07)
        </h2>
        <p className="mt-1 text-xs text-slate-400">
          Models register in CANDIDATE stage and require offline benchmark verification plus
          SECURITY_ADMIN approval before PRODUCTION promotion.
        </p>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2">Model / Policy</th>
                <th className="py-2">Evaluation Regime</th>
                <th className="py-2">Primary Score</th>
                <th className="py-2">FPR / FP Cost</th>
                <th className="py-2">Calibration / Safety</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {BENCHMARK_ROWS.map((row) => (
                <tr key={row.model}>
                  <td className="py-2.5 font-mono text-white">{row.model}</td>
                  <td className="py-2.5 text-slate-300">{row.regime}</td>
                  <td className="py-2.5 font-mono text-emerald-300">{row.prAuc}</td>
                  <td className="py-2.5 font-mono text-cyan-300">{row.fpr}</td>
                  <td className="py-2.5 font-mono text-amber-300">{row.ece}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
