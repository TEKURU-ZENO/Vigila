# VIGILIA Operational Runbooks (Phase 24 — Authorized Test & Production-Hardened Procedures)

> Standard Operating Procedures (SOPs) for operating, recovering, and auditing VIGILIA across multi-node deployments (`PostgreSQL`, `Redis`, `Kafka`, `Elasticsearch`, `Neo4j`, `FastAPI`, and `Next.js Command Center`).

---

## Runbook 1 — Global Emergency Stop (`INV-04`, Fail-Closed)

1. **Engage:** `POST /api/v1/governance/emergency-stop` with `{"active": true, "reason": "<incident-ticket>"}` (requires `SECURITY_ADMIN` or `INCIDENT_COMMANDER` JWT).
2. **In-Flight Behavior:** `FaultTolerantResponseExecutor` re-checks `SafetyGuard.is_emergency_stop_active()` immediately before and after adapter commit. Any in-flight containment triggers an immediate compensating rollback.
3. **Redis Outage Fail-Closed Check:** If Redis becomes unreachable, `SafetyGuard.is_emergency_stop_active()` automatically returns `True` (fail-closed) — zero automated containments execute during control-plane partitions.
4. **Release:** Verify incident stabilization, confirm zero orphaned leases via `reconcile_orphaned_executions()`, then release with `{"active": false, "reason": "<verified-clearance>"}`.

---

## Runbook 2 — Kafka Broker / Dead-Letter Queue (DLQ) Recovery

1. **Detect:** Monitor `vigilia_ingestion_dlq_total` and consumer lag in Prometheus/Grafana.
2. **Isolate:** Inspect malformed or oversized events in topic `vigilia.dlq` without halting live flow ingestion (`network.flows`, `dns.events`).
3. **Replay:** After schema/collector fix, replay bounded time windows using idempotent `event_id` deduplication (`SlidingWindowDeduplicator` prevents duplicate alert storms).

---

## Runbook 3 — PostgreSQL & Persistent Approval Ledger Recovery

1. **Backup:** Run `scripts/ops/backup_postgres.sh` on scheduled snapshots; verify SHA-256 checksums.
2. **Crash Recovery:** After any API worker crash during containment, run `FaultTolerantResponseExecutor.reconcile_orphaned_executions()`. Any active containment lacking a durable ledger receipt is safely rolled back and marked `VERIFICATION_INCONCLUSIVE`.
3. **Replay Prevention Across Restarts:** `PersistentApprovalLedger` stores every consumed `action_id` + `plan_digest` + `policy_version` in durable SQL storage, blocking ticket replay even after full process restarts.

---

## Runbook 4 — Neo4j Temporal Graph Recovery & Snapshot Rebuild

1. **Health Check:** Verify Neo4j Bolt connectivity and uniqueness constraints on `Entity(node_id)`.
2. **Deterministic Rebuild:** If Neo4j requires recovery, replay normalized `network.flows`, `dns.events`, `identity.events`, and `endpoint.events` through `build_temporal_snapshot(..., event_time_cutoff=...)`. Canonical `(timestamp, event_id)` sorting guarantees byte-identical graph state regardless of event arrival order.

---

## Runbook 5 — Multi-Agent Orchestrator (`SENTINEL`–`MNEMOS`) Failure Recovery

1. **Bounded Failure:** Every agent operates under strict typed Pydantic state, tool allowlists, and `SOPHIA` counterevidence + prompt-injection validation (`INV-08`).
2. **Fallback Mode:** If an LLM reasoning worker fails or times out, deterministic Layer 4 detection, Layer 5 correlation, and Layer 8 Policy Engine continue operating independently.
3. **Memory Hygiene:** Never allow unverified alerts into `MNEMOS` procedural memory; only `VERIFIED_EFFECTIVE` outcomes may be promoted.

---

## Runbook 6 — Execution Maturity Promotion Protocol (`ISOLATED_LAB` → `AUTHORIZED_TEST_NETWORK` → `PRODUCTION_APPROVED`)

1. Maturity promotion is governed by `MaturityPromotionRecord` (`backend/response/safety/leases.py`) and **cannot** be triggered by ML models, RL agents, or API configuration toggles.
2. Moving above `ISOLATED_LAB` mandates:
   - Dual distinct human sign-off (`security_approver != operations_approver`) + documented `change_ticket_id`.
   - Scoped adapter allowlists (`ScopedExecutionAdapter`) restricting target segments and host prefixes.
   - Passing Phase 24 fault-injection suite (`pytest tests/security/test_phase24_operational_validation.py -v`).
   - Verified independent post-action telemetry pipeline (`telemetry_coverage_ratio >= 0.50`).
