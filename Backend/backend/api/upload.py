import os
import uuid
import pandas as pd
from fastapi import APIRouter, UploadFile, File, HTTPException, Depends
from sqlalchemy.orm import Session
from backend.database.database import get_db
from backend.database.models import DatasetMeta
from backend.pipeline.ingestion import load_and_inspect_csv

router = APIRouter(prefix="/api", tags=["Upload"])

from backend.services.pipeline_service import UPLOAD_DIR

@router.post("/upload")
async def upload_csv(file: UploadFile = File(...), db: Session = Depends(get_db)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are allowed.")
        
    os.makedirs(UPLOAD_DIR, exist_ok=True)
    dataset_id = str(uuid.uuid4())[:8]
    file_path = os.path.join(UPLOAD_DIR, f"{dataset_id}_{os.path.basename(file.filename)}")
    
    try:
        contents = await file.read()
        with open(file_path, "wb") as f:
            f.write(contents)
            
        df, profile = load_and_inspect_csv(file_path)
        
        db_meta = DatasetMeta(
            id=dataset_id,
            filename=file.filename,
            row_count=profile["total_records"],
            col_count=profile["total_columns"],
            profile_json=profile,
            status="UPLOADED"
        )
        db.add(db_meta)
        db.commit()
        
        return {
            "dataset_id": dataset_id,
            "filename": file.filename,
            "file_path": file_path,
            "profile": profile,
            "message": "File uploaded and validated successfully."
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Dataset processing error: {str(e)}")
