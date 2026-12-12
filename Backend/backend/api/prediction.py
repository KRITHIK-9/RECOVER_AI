from fastapi import APIRouter, HTTPException

from backend.pipeline.ingestion import load_and_inspect_csv
from backend.pipeline.prediction import predict_transactions, RISK_LOW_THRESHOLD, RISK_HIGH_THRESHOLD
from backend.services.pipeline_service import resolve_dataset_file

router = APIRouter(prefix="/api", tags=["Prediction"])


@router.post("/predict")
def run_predictions(dataset_id: str, low_thresh: float = RISK_LOW_THRESHOLD, med_thresh: float = RISK_HIGH_THRESHOLD):
    """Failure probability and risk tier for each transaction (LOW < low_thresh <= MEDIUM < med_thresh <= HIGH)."""
    try:
        _, path, _ = resolve_dataset_file(dataset_id)
        df, _ = load_and_inspect_csv(path)
        df_pred = predict_transactions(df, low_thresh=low_thresh, med_thresh=med_thresh)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")
    records = df_pred[["transaction_id", "failure_probability", "risk_level", "predicted_status"]].head(100)
    return {"dataset_id": dataset_id, "total_predicted": len(df_pred),
            "risk_distribution": df_pred["risk_level"].value_counts().to_dict(),
            "sample_predictions": records.to_dict(orient="records")}
