from typing import Optional

from fastapi import APIRouter, HTTPException, Depends, Query
from sqlalchemy.orm import Session

from backend.database.database import get_db
from backend.database.models import EvaluationRunRecord
from backend.services.pipeline_service import run_evaluation_for_dataset

router = APIRouter(prefix="/api", tags=["Evaluation (Rule-based vs ML-only vs Agentic)"])


@router.post("/evaluate")
def evaluate(dataset_id: Optional[str] = None, max_attempts: int = Query(2, ge=1, le=5),
             use_llm: bool = Query(False, description="Let the agent call Gemini during evaluation (costs API calls)"),
             population: str = Query("test", pattern="^(test|all_failed)$"), seed: int = 42,
             db: Session = Depends(get_db)):
    """Compare the three recovery approaches on the same failed transactions with the same simulator."""
    try:
        return run_evaluation_for_dataset(db, dataset_id, max_attempts=max_attempts, use_llm=use_llm,
                                          population=population, seed=seed)
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=f"{e}. Run /api/analyze or /api/train first.")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/evaluation/latest")
def latest_evaluation(dataset_id: Optional[str] = None, db: Session = Depends(get_db)):
    q = db.query(EvaluationRunRecord)
    if dataset_id:
        q = q.filter(EvaluationRunRecord.dataset_id == dataset_id)
    run = q.order_by(EvaluationRunRecord.created_at.desc()).first()
    if not run:
        raise HTTPException(status_code=404, detail="No evaluation run found.")
    return run.result_json
