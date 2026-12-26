"use client";

const BENCHMARK_ROWS = [
  { model: "LightGBM / HGB", regime: "CICIDS2017 Real (959k cells)", prAuc: "PR-AUC 0.875", fpr: "0.011", ece: "5.19 ms p95" },
  { model: "Temporal Transformer", regime: "CICIDS2017 Session Shift", prAuc: "ROC-AUC 0.968", fpr: "0.024", ece: "F1 0.708" },
  { model: "PyTorch Autoencoder", regime: "CICIDS2017 Unsupervised", prAuc: "ROC-AUC 0.959", fpr: "0.062", ece: "PR-AUC 0.833" },
  { model: "Random Forest", regime: "NSL-KDD Compact (67k cells)", prAuc: "PR-AUC 0.995", fpr: "0.046", ece: "ECE 0.024" },
  { model: "XGBoost -> TON_IoT", regime: "Zero-Shot Cross-Dataset (70k)", prAuc: "PR-AUC 0.798", fpr: "Shift Detected", ece: "Needs Recal." },
  { model: "DQN + Policy Shield", regime: "Digital Twin (Seen / Unseen)", prAuc: "+30.5 / +31.1", fpr: "0.0 FP", ece: "0 Violations" },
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
