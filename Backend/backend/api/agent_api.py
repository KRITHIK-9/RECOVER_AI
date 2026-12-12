from typing import Optional, Dict, Any

from fastapi import APIRouter, HTTPException, Depends, Query
from sqlalchemy.orm import Session

from backend.agent.recovery_agent import execute_agent_recovery_workflow, process_batch_agent_recoveries
from backend.database.database import get_db
from backend.database.models import (TransactionRecord, AttemptRecord, DecisionTraceRecord, PolicyDecisionRecord,
                                     EscalationRecord)
from backend.services.metrics import compute_revenue_metrics
from backend.services.pipeline_service import resolve_dataset_file, score_dataframe
from backend.pipeline.ingestion import load_and_inspect_csv

router = APIRouter(prefix="/api", tags=["Agentic AI & Recovery Services"])


@router.post("/agent/analyze")
def analyze_single_transaction(txn: Dict[str, Any], max_attempts: int = Query(2, ge=1, le=5), use_llm: bool = True):
    """Run the policy-gated agent loop on one transaction JSON (must include payment_status and amount)."""
    try:
        return execute_agent_recovery_workflow(txn, max_attempts=max_attempts, use_llm=use_llm)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent transaction analysis failed: {e}")


@router.post("/agent/recover")
def run_batch_agent_recovery(dataset_id: str, max_attempts: int = Query(2, ge=1, le=5), use_llm: bool = True):
    """Run the agent over a dataset without persisting (preview)."""
    try:
        _, path, _ = resolve_dataset_file(dataset_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    try:
        df, _ = load_and_inspect_csv(path)
        df_out, attempts, traces, decisions = process_batch_agent_recoveries(score_dataframe(df), max_attempts, use_llm)
        return {"dataset_id": dataset_id, "metrics": compute_revenue_metrics(df_out, attempts),
                "sample_traces": [t for t in traces if t["final_outcome"] != "NOT_APPLICABLE"][:10]}
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Batch agent recovery failed: {e}")


def _attempts(db, txn_id):
    rows = db.query(AttemptRecord).filter(AttemptRecord.transaction_id == txn_id).order_by(AttemptRecord.attempt_number).all()
    return [{"attempt_number": a.attempt_number, "action": a.action, "result_status": a.result_status,
             "message": a.result_message, "recovered_amount": a.recovered_amount, "provider": a.provider,
             "decision_source": a.decision_source, "provider_reference": a.provider_reference} for a in rows]


def _policy(db, txn_id):
    rows = db.query(PolicyDecisionRecord).filter(PolicyDecisionRecord.transaction_id == txn_id).order_by(
        PolicyDecisionRecord.attempt_number, PolicyDecisionRecord.proposal_number, PolicyDecisionRecord.id).all()
    return [{"attempt_number": p.attempt_number, "proposal_number": p.proposal_number, "proposed_by": p.proposed_by,
             "action": p.action, "verdict": p.verdict, "rules_violated": p.rules_violated, "reason": p.reason,
             "timestamp": p.timestamp} for p in rows]


@router.get("/agent/trace/{transaction_id}")
def get_agent_trace(transaction_id: str, db: Session = Depends(get_db)):
    trace = db.query(DecisionTraceRecord).filter(DecisionTraceRecord.transaction_id == transaction_id).first()
    if not trace:
        raise HTTPException(status_code=404, detail=f"Decision trace for '{transaction_id}' not found.")
    return {
        "transaction_id": trace.transaction_id, "ml_prediction": trace.ml_prediction,
        "failure_probability": trace.failure_probability, "risk_level": trace.risk_level,
        "failure_reason": trace.failure_reason, "context_considered": trace.context_considered,
        "agent_decision": trace.agent_decision, "selected_action": trace.selected_action,
        "tool_executed": trace.tool_executed, "tool_result": trace.tool_result,
        "number_of_attempts": trace.number_of_attempts, "reevaluation_result": trace.reevaluation_result,
        "final_outcome": trace.final_outcome, "decision_source": trace.decision_source,
        "confidence": trace.confidence, "timestamp": trace.timestamp,
        "attempts": _attempts(db, transaction_id), "policy_decisions": _policy(db, transaction_id),
    }


# NOTE: declared before /recovery/{transaction_id} so "strategies" is not captured as an id
@router.get("/recovery/strategies")
def get_strategy_analytics(dataset_id: Optional[str] = None, db: Session = Depends(get_db)):
    from backend.api.analysis import get_metrics
    metrics = get_metrics(dataset_id, db)
    if "strategy_analytics" not in metrics:
        return {"message": "No transaction strategy data available."}
    return {"strategy_analytics": metrics["strategy_analytics"], "recovery_actions_summary": metrics["recovery_actions"]}


@router.get("/recovery/{transaction_id}")
def get_transaction_recovery_profile(transaction_id: str, db: Session = Depends(get_db)):
    t = db.query(TransactionRecord).filter(TransactionRecord.transaction_id == transaction_id).first()
    if not t:
        raise HTTPException(status_code=404, detail=f"Transaction '{transaction_id}' not found.")
    rec = t.recovery
    trace = db.query(DecisionTraceRecord).filter(DecisionTraceRecord.transaction_id == transaction_id).first()
    esc = db.query(EscalationRecord).filter(EscalationRecord.transaction_id == transaction_id).first()
    return {
        "transaction_id": t.transaction_id, "dataset_id": t.dataset_id, "amount": t.amount,
        "payment_method": t.payment_method, "bank": t.bank, "transaction_hour": t.transaction_hour,
        "device_type": t.device_type, "network_type": t.network_type,
        "authentication_status": t.authentication_status, "gateway": t.gateway, "gateway_status": t.gateway_status,
        "retry_count": t.retry_count, "actual_payment_status": t.actual_payment_status,
        "failure_probability": t.failure_probability, "risk_level": t.risk_level,
        "predicted_status": t.predicted_status,
        "failure_reason": t.actual_failure_reason if t.actual_failure_reason not in ("None", "", None) else t.predicted_failure_reason,
        "contributing_factors": t.contributing_factors or [], "confidence_score": t.confidence_score or 0.75,
        "decision_source": rec.decision_source if rec else t.decision_source,
        "recommended_action": rec.recommended_action if rec else "NO_ACTION",
        "priority": rec.priority if rec else "LOW",
        "agent_reasoning": rec.agent_reasoning if rec else "No agent reasoning logged.",
        "expected_recovery": rec.expected_recovery if rec else "NONE",
        "recovery_status": rec.recovery_status if rec else "NOT_APPLICABLE",
        "recovered_amount": rec.recovered_amount if rec else 0.0,
        "number_of_attempts": rec.number_of_attempts if rec else 0,
        "policy_rejections": rec.policy_rejections if rec else 0,
        "latency_ms": rec.latency_ms if rec else None,
        "attempts": _attempts(db, transaction_id),
        "policy_decisions": _policy(db, transaction_id),
        "escalation": None if not esc else {"id": esc.id, "status": esc.status, "proposed_action": esc.proposed_action,
                                            "reason": esc.reason, "reviewer_note": esc.reviewer_note,
                                            "resolution_outcome": esc.resolution_outcome},
        "reevaluation_result": trace.reevaluation_result if trace else None,
    }
