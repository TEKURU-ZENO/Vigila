"""AutonomousResponseEngine coordinating the complete 10-step Layer 8 Response Lifecycle."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.governance.permissions.rbac import AuthenticatedPrincipal
from backend.governance.safety.guard import AssetTier
from backend.ingestion.kafka.pipeline import KafkaBrokerProtocol
from backend.ingestion.kafka.topics import KafkaTopic
from backend.response.approval.manager import ApprovalManager, ApprovalStatus, ApprovalTicket
from backend.response.execution.executor import ExecutionReceipt, LabExecutionAdapter
from backend.response.planner.planner import ResponseActionPlan, ResponsePlanner
from backend.response.policy_engine.engine import (
    PolicyDecision,
    PolicyEngine,
    PolicyEvaluationResult,
    ResponseActionType,
)
from backend.response.rollback.manager import RollbackManager
from backend.response.runtime.execution_service import ResponseExecutionService
from backend.response.safety.leases import ExecutionLeaseManager, ExecutionMaturity, MaturityPromotionRecord
from backend.response.verification.verifier import (
    IndependentVerificationEvidence,
    VerificationEngine,
    VerificationOutcome,
)


@dataclass(slots=True)
class ResponseSubmissionResult:
    """Outcome of submitting a defensive plan into the 10-step response lifecycle."""

    plan: ResponseActionPlan
    policy_evaluation: PolicyEvaluationResult
    approval_ticket: ApprovalTicket | None = None
    execution_receipt: ExecutionReceipt | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "plan": self.plan.to_dict(),
            "policy_evaluation": self.policy_evaluation.to_dict(),
            "approval_ticket": self.approval_ticket.to_dict() if self.approval_ticket else None,
            "execution_receipt": self.execution_receipt.to_dict() if self.execution_receipt else None,
        }


class AutonomousResponseEngine:
    """End-to-end 10-step Response Engine: Plan -> Policy -> Approval -> Execute -> Verify -> Rollback."""

    def __init__(
        self,
        *,
        policy_engine: PolicyEngine,
        adapter: LabExecutionAdapter | None = None,
        approval_manager: ApprovalManager | None = None,
        lease_manager: ExecutionLeaseManager | None = None,
        kafka_broker: KafkaBrokerProtocol | None = None,
        runtime_db_path: Path | str | None = None,
        maturity: ExecutionMaturity = ExecutionMaturity.ISOLATED_LAB,
        allowed_segments: set[str] | None = None,
        allowed_target_prefixes: tuple[str, ...] = (),
        coordination_db_url: str | None = None,
    ) -> None:
        self.policy_engine = policy_engine
        self.adapter = adapter or LabExecutionAdapter()
        if coordination_db_url is not None and approval_manager is None:
            from backend.response.coordination.postgres_backend import (
                PostgresApprovalTicketStore,
                PostgresPolicyQuotaStore,
            )

            self.approval_manager = ApprovalManager(ticket_store=PostgresApprovalTicketStore(coordination_db_url))
            if policy_engine.quota_store is None:
                policy_engine.quota_store = PostgresPolicyQuotaStore(coordination_db_url)
        else:
            self.approval_manager = approval_manager or ApprovalManager()
            if coordination_db_url is not None and policy_engine.quota_store is None:
                from backend.response.coordination.postgres_backend import PostgresPolicyQuotaStore

                policy_engine.quota_store = PostgresPolicyQuotaStore(coordination_db_url)
        self.lease_manager = lease_manager or ExecutionLeaseManager()
        self.execution_service = ResponseExecutionService(
            safety_guard=policy_engine.safety_guard,
            adapter=self.adapter,
            runtime_db_path=runtime_db_path,
            maturity=maturity,
            allowed_segments=allowed_segments,
            allowed_target_prefixes=allowed_target_prefixes,
            coordination_db_url=coordination_db_url,
        )
        self.rollback_manager = RollbackManager(self.adapter)
        self.kafka_broker = kafka_broker

    def promote_maturity(self, record: MaturityPromotionRecord, *, requested_by_agent: bool = False) -> ExecutionMaturity:
        """Enforce dual-control maturity promotion directly on the unified runtime."""
        return self.execution_service.promote_maturity(record, requested_by_agent=requested_by_agent)

    def _emit_response_event(self, event_type: str, payload: dict[str, Any]) -> None:
        if self.kafka_broker is not None:
            key = str(payload.get("incident_id") or payload.get("action_id") or "response")
            self.kafka_broker.publish(
                KafkaTopic.RESPONSE_EVENTS.value,
                key,
                {"event_type": event_type, **payload},
            )

    def propose_and_handle(
        self,
        *,
        incident_id: str,
        action_type: ResponseActionType,
        target_entity: str,
        target_asset_tier: AssetTier,
        confidence: float,
        corroborating_signals: int,
        ttl_seconds: int = 900,
        rationale: str = "",
        idempotency_key: str | None = None,
        target_segment: str = "default",
    ) -> ResponseSubmissionResult:
        """Execute Planning -> Risk Evaluation -> Policy Validation -> Approval Gate or Execution."""
        plan = ResponsePlanner.build_plan(
            incident_id=incident_id,
            action_type=action_type,
            target_entity=target_entity,
            target_asset_tier=target_asset_tier,
            confidence=confidence,
            corroborating_signals=corroborating_signals,
            ttl_seconds=ttl_seconds,
            rationale=rationale,
            idempotency_key=idempotency_key,
            target_segment=target_segment,
        )
        verdict = self.policy_engine.evaluate(
            action_type=plan.action_type,
            target_tier=plan.target_asset_tier,
            confidence=plan.confidence,
            corroborating_signals=plan.corroborating_signals,
            ttl_seconds=plan.ttl_seconds,
            human_approved=False,
            target_segment=plan.target_segment,
        )

        if verdict.decision == PolicyDecision.DENY:
            self._emit_response_event("response.denied", {"plan": plan.to_dict(), "verdict": verdict.to_dict()})
            return ResponseSubmissionResult(plan=plan, policy_evaluation=verdict)

        if verdict.decision == PolicyDecision.REQUIRE_APPROVAL:
            ticket = self.approval_manager.submit_for_approval(
                plan,
                requires_high_tier_approver=verdict.requires_high_tier_approver,
                policy_version=verdict.policy_version,
            )
            self._emit_response_event("response.approval_requested", ticket.to_dict())
            return ResponseSubmissionResult(plan=plan, policy_evaluation=verdict, approval_ticket=ticket)

        # PolicyDecision.ALLOW -> route through unified ResponseExecutionService (no bypass path!)
        receipt = self.execution_service.execute_authorized_plan(
            plan,
            autonomy_mode=self.policy_engine.autonomy_mode,
            policy_decision=verdict.decision,
            policy_rule_id=verdict.rule_id,
            policy_version=verdict.policy_version,
            require_durable_approval_consume=False,
        )
        if not receipt.idempotent_replay:
            self.policy_engine.record_automated_execution(segment=plan.target_segment)
        self._emit_response_event("response.executed", receipt.to_dict())
        return ResponseSubmissionResult(plan=plan, policy_evaluation=verdict, execution_receipt=receipt)

    def resolve_approval(
        self,
        action_id: str,
        *,
        principal: AuthenticatedPrincipal,
        approve: bool,
        justification: str,
    ) -> ResponseSubmissionResult:
        """Record human decision; verify digest, expiry, policy-version & durable single-use before executing."""
        ticket = self.approval_manager.decide(
            action_id,
            principal=principal,
            approve=approve,
            justification=justification,
        )
        verdict = self.policy_engine.evaluate(
            action_type=ticket.plan.action_type,
            target_tier=ticket.plan.target_asset_tier,
            confidence=ticket.plan.confidence,
            corroborating_signals=ticket.plan.corroborating_signals,
            ttl_seconds=ticket.plan.ttl_seconds,
            human_approved=approve,
            target_segment=ticket.plan.target_segment,
            expected_policy_version=ticket.policy_version,
        )
        if not approve or verdict.decision != PolicyDecision.ALLOW:
            self._emit_response_event("response.rejected_or_denied", ticket.to_dict())
            return ResponseSubmissionResult(plan=ticket.plan, policy_evaluation=verdict, approval_ticket=ticket)

        # Separate verification & single-use consumption boundary (in-memory + durable SQLite ledger)
        self.approval_manager.verify_and_consume(
            action_id,
            expected_plan_digest=ticket.plan.compute_digest(),
            current_policy_version=self.policy_engine.policy_version,
        )

        receipt = self.execution_service.execute_authorized_plan(
            ticket.plan,
            autonomy_mode=self.policy_engine.autonomy_mode,
            policy_decision=verdict.decision,
            policy_rule_id=verdict.rule_id,
            policy_version=verdict.policy_version,
            approved_by=principal.username,
            require_durable_approval_consume=True,
        )
        if not receipt.idempotent_replay:
            self.policy_engine.record_manual_execution(segment=ticket.plan.target_segment)
        self._emit_response_event("response.executed_after_approval", receipt.to_dict())
        return ResponseSubmissionResult(
            plan=ticket.plan,
            policy_evaluation=verdict,
            approval_ticket=ticket,
            execution_receipt=receipt,
        )

    def verify_action(
        self,
        action_id: str,
        *,
        post_action_malicious_events: int = 0,
        confirmed_false_positive: bool = False,
        evidence: IndependentVerificationEvidence | None = None,
    ) -> tuple[VerificationOutcome, ExecutionReceipt]:
        """Verify real post-action impact and automatically roll back on confirmed false positive."""
        receipt = self.adapter.receipts_by_id[action_id]
        outcome = VerificationEngine.verify(
            receipt,
            post_action_malicious_events=post_action_malicious_events,
            confirmed_false_positive=confirmed_false_positive,
            evidence=evidence,
        )
        if outcome.should_rollback:
            self.rollback_manager.rollback_action(action_id, reason=outcome.summary)
            self._emit_response_event("response.auto_rolled_back", receipt.to_dict())
        else:
            self._emit_response_event("response.verified", outcome.to_dict())
        self.execution_service.record_verification_outcome(action_id, outcome.status, summary=outcome.summary)
        return outcome, receipt

    def rollback(self, action_id: str, *, reason: str) -> ExecutionReceipt:
        """Manually roll back an executed containment action and record durable journal transition."""
        receipt = self.rollback_manager.rollback_action(action_id, reason=reason)
        if self.execution_service.intent_journal.get_intent(action_id) is not None:
            from backend.response.runtime.execution_journal import ExecutionLifecycleState

            self.execution_service.intent_journal.transition(
                action_id,
                ExecutionLifecycleState.ROLLED_BACK,
                detail=f"Manual rollback completed: {reason}",
            )
        self._emit_response_event("response.rolled_back", receipt.to_dict())
        return receipt

    def list_pending_approvals(self) -> list[ApprovalTicket]:
        return [t for t in self.approval_manager.list_pending() if t.status == ApprovalStatus.PENDING]
