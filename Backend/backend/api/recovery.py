from fastapi import APIRouter, HTTPException, Query

from backend.agent.recovery_agent import process_batch_agent_recoveries
from backend.pipeline.ingestion import load_and_inspect_csv
from backend.services.metrics import compute_revenue_metrics
from backend.services.pipeline_service import resolve_dataset_file, score_dataframe

router = APIRouter(prefix="/api", tags=["Recovery"])


@router.post("/recover")
def run_recovery_pipeline(dataset_id: str, max_attempts: int = Query(2, ge=1, le=5), use_llm: bool = True):
    """Predict, diagnose and run policy-gated recovery on a dataset with the current model (not persisted)."""
    try:
        _, path, _ = resolve_dataset_file(dataset_id)
        df, _ = load_and_inspect_csv(path)
        df_out, attempts, _, _ = process_batch_agent_recoveries(score_dataframe(df), max_attempts, use_llm)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Recovery pipeline failed: {e}")
    cols = ["transaction_id", "failure_probability", "risk_level", "predicted_failure_reason", "recommended_action",
            "agent_reasoning", "recovery_status", "recovered_amount", "number_of_attempts"]
    sample = df_out[df_out["recovery_status"] != "NOT_APPLICABLE"][cols].head(50)
    return {"dataset_id": dataset_id, "metrics": compute_revenue_metrics(df_out, attempts),
            "sample_recoveries": sample.to_dict(orient="records")}
