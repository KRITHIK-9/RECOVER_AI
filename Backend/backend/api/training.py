import uuid
from typing import Optional

from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session

from backend.database.database import get_db
from backend.database.models import ModelMeta
from backend.pipeline.ingestion import load_and_inspect_csv
from backend.pipeline.model_training import train_models, MODEL_PATH
from backend.pipeline.prediction import load_best_model
from backend.services.pipeline_service import resolve_dataset_file

router = APIRouter(prefix="/api", tags=["Training"])


@router.post("/train")
def train_model(dataset_id: Optional[str] = None, db: Session = Depends(get_db)):
    """Train LR / RF / GB with leakage control and select the best model (sample dataset if no id)."""
    try:
        _, path, _ = resolve_dataset_file(dataset_id)
        df, _ = load_and_inspect_csv(path)
        report = train_models(df)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    m = report["metrics"]
    db.query(ModelMeta).update({ModelMeta.is_selected: False})
    model_id = uuid.uuid4().hex[:8]
    db.add(ModelMeta(id=model_id, model_name=report["selected_model"], accuracy=m["accuracy"], precision=m["precision"],
                     recall=m["recall"], f1_score=m["f1_score"], roc_auc=m["roc_auc"],
                     confusion_matrix=m["confusion_matrix"], model_path=MODEL_PATH, pipeline_path=MODEL_PATH,
                     is_selected=True, metrics_json={"candidates": report["candidate_models"],
                                                     "leakage_report": report["leakage_report"]}))
    db.commit()
    report = {k: v for k, v in report.items() if k != "test_transaction_ids"}
    return {"model_id": model_id, **report, "message": "Model training completed successfully."}


@router.get("/model/status")
def get_model_status():
    try:
        b = load_best_model()
    except FileNotFoundError:
        return {"has_trained_model": False, "message": "No model trained yet."}
    return {"has_trained_model": True, "selected_model": b["model_name"], "metrics": b["metrics"],
            "trained_at": b.get("trained_at")}


@router.get("/model/report")
def get_model_report():
    """Full model report: all candidates, leakage audit, features used and global feature importance."""
    try:
        b = load_best_model()
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="No model trained yet.")
    return {k: b.get(k) for k in ["model_name", "target", "metrics", "all_metrics", "leakage_report", "leakage_mode",
                                  "feature_names", "feature_importance", "feature_stats", "train_size", "test_size",
                                  "trained_at"]}
