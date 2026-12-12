import datetime
from typing import Optional, Dict, Any, List

from fastapi import APIRouter, HTTPException, Depends, Query
from pydantic import BaseModel
from sqlalchemy import func
from sqlalchemy.orm import Session

from backend.database.database import get_db
from backend.database.models import (PolicyDecisionRecord, EscalationRecord, TransactionRecord, AttemptRecord)
from backend.policy.policy_engine import (load_policy, save_policy, PolicyConfig, evaluate_action, eligible_actions,
                                          APPROVED)
from backend.tools.recovery_tools import execute_recovery_tool

router = APIRouter(prefix="/api", tags=["Policy, Safety & Human Review"])


@router.get("/policy")
def get_policy():
    """Active deterministic policy configuration."""
    return load_policy().to_dict()


@router.put("/policy")
def update_policy(update: Dict[str, Any]):
    """Update one or more policy fields (persisted to config/policy.json)."""
    current = load_policy().to_dict()
    unknown = [k for k in update if k not in current]
    if unknown:
        raise HTTPException(status_code=400, detail=f"Unknown policy field(s): {unknown}")
    current.update(update)
    try:
        return save_policy(PolicyConfig.from_dict(current)).to_dict()
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=400, detail=str(e))


class PolicyCheckRequest(BaseModel):
    action: str
    transaction: Dict[str, Any]
    history: Optional[List[Dict[str, Any]]] = None


@router.post("/policy/check")
def check_action(req: PolicyCheckRequest):
    """Dry-run the policy engine for one proposed action."""
    decision = evaluate_action(req.action, req.transaction, req.history or [])
    return {**decision.to_dict(), "eligible_actions": eligible_actions(req.transaction)}


@router.get("/policy/decisions")
def list_policy_decisions(dataset_id: Optional[str] = None, transaction_id: Optional[str] = None,
                          verdict: Optional[str] = None, limit: int = Query(200, ge=1, le=5000),
                          db: Session = Depends(get_db)):
    q = db.query(PolicyDecisionRecord)
    if dataset_id:
        q = q.filter(PolicyDecisionRecord.dataset_id == dataset_id)
    if transaction_id:
        q = q.filter(PolicyDecisionRecord.transaction_id == transaction_id)
    if verdict:
        q = q.filter(PolicyDecisionRecord.verdict == verdict.upper())
    rows = q.order_by(PolicyDecisionRecord.id.desc()).limit(limit).all()
    return [{"transaction_id": r.transaction_id, "attempt_number": r.attempt_number,
             "proposal_number": r.proposal_number, "proposed_by": r.proposed_by, "action": r.action,
             "verdict": r.verdict, "rules_violated": r.rules_violated, "reason": r.reason} for r in rows]


@router.get("/policy/summary")
def policy_summary(dataset_id: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(PolicyDecisionRecord)
    if dataset_id:
        q = q.filter(PolicyDecisionRecord.dataset_id == dataset_id)
    rows = q.all()
    verdicts: Dict[str, int] = {}
    rules: Dict[str, int] = {}
    by_source: Dict[str, Dict[str, int]] = {}
    for r in rows:
        verdicts[r.verdict] = verdicts.get(r.verdict, 0) + 1
        src = by_source.setdefault(r.proposed_by, {})
        src[r.verdict] = src.get(r.verdict, 0) + 1
        for rule in r.rules_violated or []:
            rules[rule] = rules.get(rule, 0) + 1
    total = len(rows)
    return {"total_proposals": total, "verdicts": verdicts, "rules_triggered": rules, "by_source": by_source,
            "policy_rejection_rate": round(100.0 * verdicts.get("REJECTED", 0) / total, 2) if total else 0.0}


def _esc_dict(e: EscalationRecord) -> Dict[str, Any]:
    return {"id": e.id, "transaction_id": e.transaction_id, "dataset_id": e.dataset_id, "amount": e.amount,
            "failure_reason": e.failure_reason, "proposed_action": e.proposed_action, "reason": e.reason,
            "status": e.status, "reviewer_note": e.reviewer_note, "resolution_outcome": e.resolution_outcome,
            "created_at": e.created_at, "resolved_at": e.resolved_at}


@router.get("/escalations")
def list_escalations(dataset_id: Optional[str] = None, status: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(EscalationRecord)
    if dataset_id:
        q = q.filter(EscalationRecord.dataset_id == dataset_id)
    if status:
        q = q.filter(EscalationRecord.status == status.upper())
    return [_esc_dict(e) for e in q.order_by(EscalationRecord.amount.desc()).all()]


class Resolution(BaseModel):
    decision: str            # APPROVE or REJECT
    reviewer_note: Optional[str] = None
    action: Optional[str] = None   # optional override of the proposed action


@router.post("/escalations/{escalation_id}/resolve")
def resolve_escalation(escalation_id: str, body: Resolution, db: Session = Depends(get_db)):
    """Human-in-the-loop decision. APPROVE executes the action (all policy rules except the
    amount limit still apply); REJECT closes the case without executing anything."""
    esc = db.query(EscalationRecord).filter(EscalationRecord.id == escalation_id).first()
    if not esc:
        raise HTTPException(status_code=404, detail="Escalation not found.")
    if esc.status != "PENDING":
        raise HTTPException(status_code=409, detail=f"Escalation already {esc.status}.")
    decision = body.decision.strip().upper()
    if decision not in ("APPROVE", "REJECT"):
        raise HTTPException(status_code=400, detail="decision must be APPROVE or REJECT")

    t = db.query(TransactionRecord).filter(TransactionRecord.transaction_id == esc.transaction_id).first()
    if not t:
        raise HTTPException(status_code=404, detail="Transaction for this escalation no longer exists.")
    rec = t.recovery
    now = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)

    if decision == "REJECT":
        esc.status, esc.reviewer_note, esc.resolved_at = "REJECTED", body.reviewer_note, now
        esc.resolution_outcome = "CLOSED_BY_REVIEWER"
        if rec:
            rec.recovery_status = "NOT_RECOVERED"
            rec.agent_reasoning = (rec.agent_reasoning or "") + f" | Human reviewer rejected recovery: {body.reviewer_note or ''}"
        db.add(PolicyDecisionRecord(transaction_id=t.transaction_id, dataset_id=esc.dataset_id, attempt_number=0,
                                    proposal_number=0, proposed_by="HUMAN_REVIEWER", action=esc.proposed_action or "NO_ACTION",
                                    verdict="REJECTED", rules_violated=[], reason="Rejected by human reviewer."))
        db.commit()
        return _esc_dict(esc)

    action = (body.action or esc.proposed_action or "").upper()
    txn = {"transaction_id": t.transaction_id, "amount": t.amount, "payment_status": t.actual_payment_status,
           "failure_reason": t.actual_failure_reason, "predicted_failure_reason": t.predicted_failure_reason,
           "retry_count": t.retry_count, "network_type": t.network_type, "transaction_hour": t.transaction_hour,
           "gateway": t.gateway, "payment_method": t.payment_method}
    history_rows = db.query(AttemptRecord).filter(AttemptRecord.transaction_id == t.transaction_id).all()
    history = [{"action": a.action, "result_status": a.result_status} for a in history_rows]
    check = evaluate_action(action, txn, history, human_approved=True)
    db.add(PolicyDecisionRecord(transaction_id=t.transaction_id, dataset_id=esc.dataset_id,
                                attempt_number=len(history) + 1, proposal_number=1, proposed_by="HUMAN_REVIEWER",
                                action=action, verdict=check.verdict, rules_violated=check.rules_violated,
                                reason=check.reason + " (human-approved)"))
    if check.verdict != APPROVED:
        db.commit()
        raise HTTPException(status_code=422, detail=f"Policy still blocks {action}: {check.reason}")

    result = execute_recovery_tool(action, t.transaction_id, txn, attempt=len(history) + 1)
    db.add(AttemptRecord(id=f"ATT_{esc.dataset_id}_{t.transaction_id}_{len(history) + 1}_human",
                         transaction_id=t.transaction_id, dataset_id=esc.dataset_id,
                         attempt_number=len(history) + 1, action=action, result_status=result["status"],
                         result_message=result.get("message", ""), recovered_amount=float(result.get("recovered_amount", 0.0)),
                         provider=result.get("provider"), decision_source="HUMAN_REVIEWER",
                         provider_reference=result.get("provider_reference")))
    esc.status, esc.reviewer_note, esc.resolved_at = "APPROVED", body.reviewer_note, now
    esc.resolution_outcome = result["status"]
    if rec:
        rec.recovery_status = result["status"]
        rec.recovered_amount = float(result.get("recovered_amount", 0.0))
        rec.recommended_action = action
        rec.number_of_attempts = (rec.number_of_attempts or 0) + 1
        rec.decision_source = "HUMAN_REVIEWER"
        rec.agent_reasoning = (rec.agent_reasoning or "") + f" | Human reviewer approved {action}: {result['status']}"
    db.commit()
    return {**_esc_dict(esc), "execution_result": result}
