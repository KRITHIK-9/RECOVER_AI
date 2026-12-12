"""
End-to-end pipeline orchestration shared by the REST API and the command-line runner.

ingest -> profile -> train & select model (leakage-safe) -> predict risk -> diagnose
-> explain -> agent + policy gate + execution loop -> metrics -> persist audit trail
"""
import datetime
import os
import time
import uuid
from typing import Dict, Any, Optional, Tuple

import pandas as pd
from sqlalchemy.orm import Session

from backend.agent.recovery_agent import process_batch_agent_recoveries, get_llm_usage, llm_configured
from backend.database.models import (DatasetMeta, ModelMeta, TransactionRecord, RecoveryRecord, AttemptRecord,
                                     DecisionTraceRecord, PolicyDecisionRecord, EscalationRecord,
                                     PipelineRunRecord, EvaluationRunRecord)
from backend.evaluation.evaluator import evaluate_approaches
from backend.pipeline.explainability import add_explainability_batch
from backend.pipeline.failure_analysis import analyze_batch_failures
from backend.pipeline.ingestion import load_and_inspect_csv
from backend.pipeline.model_training import train_models, MODEL_PATH
from backend.pipeline.prediction import predict_transactions, load_best_model
from backend.pipeline.profiling import profile_dataset
from backend.policy.policy_engine import load_policy
from backend.services.metrics import compute_revenue_metrics

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
UPLOAD_DIR = os.getenv("RECOVERAI_UPLOAD_DIR") or os.path.join(PROJECT_ROOT, "backend", "uploads")
SAMPLE_PATH = os.path.join(PROJECT_ROOT, "data", "recoverai_payment_transactions_20000.csv")
SAMPLE_ID = "sample_20k"


def resolve_dataset_file(dataset_id: Optional[str]) -> Tuple[str, str, str]:
    """Return (dataset_id, file_path, filename) for an uploaded dataset id or the sample dataset."""
    if not dataset_id or dataset_id == SAMPLE_ID:
        if not os.path.exists(SAMPLE_PATH):
            raise FileNotFoundError("Default sample dataset not found in data/.")
        return SAMPLE_ID, SAMPLE_PATH, os.path.basename(SAMPLE_PATH)
    if os.path.isdir(UPLOAD_DIR):
        for f in os.listdir(UPLOAD_DIR):
            if f.startswith(f"{dataset_id}_"):
                return dataset_id, os.path.join(UPLOAD_DIR, f), f.split("_", 1)[1]
    raise FileNotFoundError(f"Dataset file for ID '{dataset_id}' not found.")


def score_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Prediction + diagnosis + explainability with the currently selected model."""
    return add_explainability_batch(analyze_batch_failures(predict_transactions(df)))


def _clean(v):
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


def run_full_pipeline(db: Session, file_path: str, dataset_id: str, filename: str, max_attempts: int = 2,
                      use_llm: bool = True, run_evaluation: bool = True) -> Dict[str, Any]:
    timings = {}
    t = time.perf_counter()
    df, _ = load_and_inspect_csv(file_path)
    profile = profile_dataset(df)
    timings["ingest_profile_s"] = round(time.perf_counter() - t, 2)

    ds = db.query(DatasetMeta).filter(DatasetMeta.id == dataset_id).first()
    if not ds:
        db.add(DatasetMeta(id=dataset_id, filename=filename, row_count=len(df), col_count=len(df.columns),
                           profile_json=profile, status="ANALYZED"))
    else:
        ds.profile_json, ds.status, ds.row_count = profile, "ANALYZED", len(df)
    db.commit()

    t = time.perf_counter()
    training = train_models(df)
    timings["training_s"] = round(time.perf_counter() - t, 2)
    m = training["metrics"]
    db.query(ModelMeta).update({ModelMeta.is_selected: False})
    db.add(ModelMeta(id=uuid.uuid4().hex[:8], model_name=training["selected_model"], accuracy=m["accuracy"],
                     precision=m["precision"], recall=m["recall"], f1_score=m["f1_score"], roc_auc=m["roc_auc"],
                     confusion_matrix=m["confusion_matrix"], model_path=MODEL_PATH, pipeline_path=MODEL_PATH,
                     is_selected=True, metrics_json={
                         "candidates": training["candidate_models"], "leakage_report": training["leakage_report"],
                         "feature_importance": training["feature_importance"], "features_used": training["features_used"],
                         "leakage_mode": training["leakage_mode"], "target": training["target"]}))
    db.commit()

    t = time.perf_counter()
    df_scored = score_dataframe(df)
    timings["predict_diagnose_explain_s"] = round(time.perf_counter() - t, 2)

    t = time.perf_counter()
    policy = load_policy()
    df_final, attempts, traces, decisions = process_batch_agent_recoveries(
        df_scored, max_attempts=max_attempts, use_llm=use_llm, policy=policy)
    timings["agent_loop_s"] = round(time.perf_counter() - t, 2)
    llm_usage = get_llm_usage()

    metrics = compute_revenue_metrics(df_final, attempts)

    evaluation = None
    if run_evaluation:
        t = time.perf_counter()
        evaluation = evaluate_approaches(df_scored, max_attempts=max_attempts, use_llm=False,
                                         test_transaction_ids=training["test_transaction_ids"], policy=policy)
        timings["evaluation_s"] = round(time.perf_counter() - t, 2)

    t = time.perf_counter()
    persist_results(db, dataset_id, df_final, attempts, traces, decisions)
    if evaluation:
        db.add(EvaluationRunRecord(id=uuid.uuid4().hex[:10], dataset_id=dataset_id, result_json=evaluation))
    timings["persist_s"] = round(time.perf_counter() - t, 2)

    summary = {
        "status": "SUCCESS",
        "dataset_id": dataset_id,
        "filename": filename,
        "run_at": datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None).isoformat(timespec="seconds") + "Z",
        "profile": profile,
        "selected_model": training["selected_model"],
        "model_metrics": training["metrics"],
        "candidate_models": training["candidate_models"],
        "leakage_report": training["leakage_report"],
        "leakage_mode": training["leakage_mode"],
        "feature_importance": training["feature_importance"],
        "features_used": training["features_used"],
        "prediction_target": training["target"],
        "revenue_metrics": metrics,
        "evaluation": evaluation,
        "policy": policy.to_dict(),
        "max_attempts": max_attempts,
        "agent_mode": "GEMINI + rule fallback" if (use_llm and llm_configured()) else "Rule engine (no LLM key)",
        "llm_usage": llm_usage,
        "payment_provider": os.getenv("PAYMENT_PROVIDER", "simulation"),
        "timings": timings,
        "message": "Pipeline executed: prediction, diagnosis, policy-gated agent recovery and evaluation.",
    }
    db.add(PipelineRunRecord(id=uuid.uuid4().hex[:10], dataset_id=dataset_id, summary_json=summary))
    db.commit()
    return summary


def persist_results(db: Session, dataset_id: str, df_final: pd.DataFrame, attempts, traces, decisions) -> None:
    for model in (DecisionTraceRecord, AttemptRecord, RecoveryRecord, PolicyDecisionRecord, EscalationRecord,
                  TransactionRecord):
        db.query(model).filter(model.dataset_id == dataset_id).delete()
    # transaction_id is the primary key: a newer dataset that reuses the same ids replaces the old rows
    ids = [str(x) for x in df_final["transaction_id"].tolist()]
    for i in range(0, len(ids), 900):
        chunk = ids[i:i + 900]
        for model in (DecisionTraceRecord, AttemptRecord, RecoveryRecord, TransactionRecord):
            db.query(model).filter(model.transaction_id.in_(chunk)).delete(synchronize_session=False)
    db.commit()

    t_objs, r_objs, e_objs = [], [], []
    for row in df_final.to_dict(orient="records"):
        tid = str(row["transaction_id"])
        t_objs.append(TransactionRecord(
            transaction_id=tid, dataset_id=dataset_id, amount=float(row.get("amount") or 0.0),
            payment_method=str(row.get("payment_method", "")), bank=str(row.get("bank", "")),
            transaction_hour=int(row["transaction_hour"]) if _clean(row.get("transaction_hour")) is not None else None,
            device_type=str(row.get("device_type", "")), network_type=str(row.get("network_type", "")),
            authentication_status=str(row.get("authentication_status", "")), gateway=str(row.get("gateway", "")),
            gateway_status=str(row.get("gateway_status", "")),
            retry_count=int(float(_clean(row.get("retry_count")) or 0)),
            actual_failure_reason=str(row.get("failure_reason", "")),
            actual_payment_status=str(row.get("payment_status", "Success")),
            failure_probability=float(row.get("failure_probability") or 0.0),
            risk_level=str(row.get("risk_level", "LOW")), predicted_status=str(row.get("predicted_status", "")),
            predicted_failure_reason=str(row.get("predicted_failure_reason", "")),
            contributing_factors=row.get("contributing_factors") or [],
            confidence_score=float(row.get("confidence_score") or 0.75),
            decision_source=str(row.get("decision_source", "RULE_BASED_FALLBACK"))))
        r_objs.append(RecoveryRecord(
            id=f"REC_{tid}", transaction_id=tid, dataset_id=dataset_id,
            recommended_action=str(row.get("recommended_action", "NO_ACTION")),
            priority=str(row.get("priority", "LOW")), agent_reasoning=str(row.get("agent_reasoning", "")),
            expected_recovery=str(row.get("expected_recovery", "NONE")),
            decision_source=str(row.get("decision_source", "RULE_BASED_FALLBACK")),
            recovery_status=str(row.get("recovery_status", "NOT_APPLICABLE")),
            recovered_amount=float(row.get("recovered_amount") or 0.0),
            number_of_attempts=int(row.get("number_of_attempts") or 0),
            policy_rejections=int(row.get("policy_rejections") or 0),
            escalated=bool(row.get("escalated")), latency_ms=float(row.get("latency_ms") or 0.0)))
        if row.get("escalated"):
            e_objs.append(EscalationRecord(
                id=f"ESC_{dataset_id}_{tid}", transaction_id=tid, dataset_id=dataset_id,
                amount=float(row.get("amount") or 0.0),
                failure_reason=str(row.get("failure_reason") or row.get("predicted_failure_reason") or ""),
                proposed_action=_clean(row.get("escalation_action")), reason=_clean(row.get("escalation_reason")),
                status="PENDING"))

    a_objs = [AttemptRecord(
        id=f"ATT_{dataset_id}_{a['transaction_id']}_{a['attempt_number']}", transaction_id=a["transaction_id"],
        dataset_id=dataset_id, attempt_number=a["attempt_number"], action=a["action"],
        result_status=a["result_status"], result_message=a.get("message", ""),
        recovered_amount=float(a.get("recovered_amount", 0.0)), provider=a.get("provider"),
        decision_source=a.get("decision_source"), provider_reference=a.get("provider_reference"))
        for a in attempts]
    d_objs = [DecisionTraceRecord(
        id=f"TRC_{dataset_id}_{tr['transaction_id']}", transaction_id=tr["transaction_id"], dataset_id=dataset_id,
        ml_prediction=tr.get("ml_prediction"), failure_probability=tr.get("failure_probability"),
        risk_level=tr.get("risk_level"), failure_reason=tr.get("failure_reason"),
        context_considered=tr.get("context_considered"), agent_decision=tr.get("agent_decision"),
        selected_action=tr.get("selected_action", "NO_ACTION"), tool_executed=tr.get("tool_executed", "none"),
        tool_result=tr.get("tool_result"), number_of_attempts=tr.get("number_of_attempts", 0),
        reevaluation_result=tr.get("reevaluation_result"), final_outcome=tr.get("final_outcome", "NOT_APPLICABLE"),
        decision_source=tr.get("decision_source", "RULE_BASED_FALLBACK"), confidence=tr.get("confidence", "MEDIUM"))
        for tr in traces]
    p_objs = [PolicyDecisionRecord(
        transaction_id=d["transaction_id"], dataset_id=dataset_id, attempt_number=d["attempt_number"],
        proposal_number=d["proposal_number"], proposed_by=d["proposed_by"], action=d["action"],
        verdict=d["verdict"], rules_violated=d["rules_violated"], reason=d["reason"]) for d in decisions]

    for objs in (t_objs, r_objs, a_objs, d_objs, p_objs, e_objs):
        db.bulk_save_objects(objs)
    db.commit()


def run_evaluation_for_dataset(db: Session, dataset_id: Optional[str], max_attempts: int = 2,
                               use_llm: bool = False, population: str = "test", seed: int = 42) -> Dict[str, Any]:
    ds_id, path, _ = resolve_dataset_file(dataset_id)
    df, _ = load_and_inspect_csv(path)
    bundle = load_best_model()
    df_scored = score_dataframe(df)
    result = evaluate_approaches(df_scored, max_attempts=max_attempts, use_llm=use_llm, population=population,
                                 test_transaction_ids=bundle.get("test_transaction_ids"), seed=seed)
    db.add(EvaluationRunRecord(id=uuid.uuid4().hex[:10], dataset_id=ds_id, result_json=result))
    db.commit()
    return result
