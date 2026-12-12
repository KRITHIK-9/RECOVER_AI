import os
import uuid
from typing import Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Depends, Query, File, UploadFile
from sqlalchemy.orm import Session

from backend.database.database import get_db
from backend.database.models import TransactionRecord, PipelineRunRecord, AttemptRecord
from backend.services.metrics import compute_revenue_metrics
from backend.services.pipeline_service import run_full_pipeline, resolve_dataset_file, UPLOAD_DIR

router = APIRouter(prefix="/api", tags=["Automated Pipeline & Metrics"])


@router.post("/analyze")
async def run_complete_automated_pipeline(
    file: Optional[UploadFile] = File(None),
    dataset_id: Optional[str] = Query(None),
    max_attempts: int = Query(2, ge=1, le=5),
    use_llm: bool = Query(True, description="Use Gemini when LLM_API_KEY is set (rule engine otherwise)"),
    run_evaluation: bool = Query(True, description="Also compare rule-based vs ML-only vs agentic recovery"),
    db: Session = Depends(get_db),
):
    """Full pipeline: ingest, profile, train (leakage-safe), predict, diagnose, explain,
    policy-gated agent recovery, metrics, evaluation and audit persistence."""
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    try:
        if file:
            if not file.filename.lower().endswith(".csv"):
                raise HTTPException(status_code=400, detail="Only CSV files are supported.")
            ds_id = uuid.uuid4().hex[:8]
            path = os.path.join(UPLOAD_DIR, f"{ds_id}_{os.path.basename(file.filename)}")
            with open(path, "wb") as fh:
                fh.write(await file.read())
            filename = file.filename
        else:
            ds_id, path, filename = resolve_dataset_file(dataset_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    try:
        return run_full_pipeline(db, path, ds_id, filename, max_attempts=max_attempts, use_llm=use_llm,
                                 run_evaluation=run_evaluation)
    except ValueError as e:
        db.rollback()
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        db.rollback()
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Pipeline execution failed: {e}")


@router.get("/analysis/latest")
def latest_analysis(dataset_id: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(PipelineRunRecord)
    if dataset_id:
        q = q.filter(PipelineRunRecord.dataset_id == dataset_id)
    run = q.order_by(PipelineRunRecord.created_at.desc()).first()
    if not run:
        raise HTTPException(status_code=404, detail="No pipeline run found. Run POST /api/analyze first.")
    return run.summary_json


def _txn_frame(db: Session, dataset_id: Optional[str]) -> pd.DataFrame:
    q = db.query(TransactionRecord)
    if dataset_id:
        q = q.filter(TransactionRecord.dataset_id == dataset_id)
    rows = []
    for t in q.all():
        r = t.recovery
        rows.append({
            "transaction_id": t.transaction_id, "amount": t.amount, "payment_status": t.actual_payment_status,
            "risk_level": t.risk_level, "recommended_action": r.recommended_action if r else "NO_ACTION",
            "recovery_status": r.recovery_status if r else "NOT_APPLICABLE",
            "recovered_amount": r.recovered_amount if r else 0.0,
            "number_of_attempts": r.number_of_attempts if r else 0,
            "policy_rejections": r.policy_rejections if r else 0,
        })
    return pd.DataFrame(rows)


@router.get("/metrics")
def get_metrics(dataset_id: Optional[str] = None, db: Session = Depends(get_db)):
    df = _txn_frame(db, dataset_id)
    if df.empty:
        return {"message": "No transactions found."}
    q = db.query(AttemptRecord)
    if dataset_id:
        q = q.filter(AttemptRecord.dataset_id == dataset_id)
    attempts = [{"action": a.action, "result_status": a.result_status, "recovered_amount": a.recovered_amount}
                for a in q.all()]
    return compute_revenue_metrics(df, attempts)


@router.get("/transactions")
def list_transactions(
    dataset_id: Optional[str] = None,
    risk_level: Optional[str] = None,
    payment_status: Optional[str] = None,
    recovery_status: Optional[str] = None,
    search: Optional[str] = None,
    limit: int = Query(100, ge=1, le=5000),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
):
    from backend.database.models import RecoveryRecord
    q = db.query(TransactionRecord)
    if dataset_id:
        q = q.filter(TransactionRecord.dataset_id == dataset_id)
    if risk_level:
        q = q.filter(TransactionRecord.risk_level == risk_level.upper())
    if payment_status:
        q = q.filter(TransactionRecord.actual_payment_status == payment_status)
    if recovery_status:
        q = q.join(RecoveryRecord).filter(RecoveryRecord.recovery_status == recovery_status.upper())
    if search:
        q = q.filter(TransactionRecord.transaction_id.ilike(f"%{search}%"))
    total = q.count()
    results = []
    for t in q.offset(offset).limit(limit).all():
        rec = t.recovery
        results.append({
            "transaction_id": t.transaction_id, "amount": t.amount, "payment_method": t.payment_method,
            "bank": t.bank, "gateway": t.gateway, "gateway_status": t.gateway_status, "retry_count": t.retry_count,
            "actual_payment_status": t.actual_payment_status, "failure_probability": t.failure_probability,
            "risk_level": t.risk_level, "predicted_status": t.predicted_status,
            "failure_reason": t.actual_failure_reason if t.actual_failure_reason not in ("None", "", None) else t.predicted_failure_reason,
            "recommended_action": rec.recommended_action if rec else "NO_ACTION",
            "priority": rec.priority if rec else "LOW",
            "decision_source": rec.decision_source if rec else t.decision_source,
            "recovery_status": rec.recovery_status if rec else "NOT_APPLICABLE",
            "recovered_amount": rec.recovered_amount if rec else 0.0,
            "number_of_attempts": rec.number_of_attempts if rec else 0,
            "policy_rejections": rec.policy_rejections if rec else 0,
        })
    return {"total_count": total, "limit": limit, "offset": offset, "transactions": results}
