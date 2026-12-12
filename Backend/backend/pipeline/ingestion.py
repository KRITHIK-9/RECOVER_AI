import os
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple

REQUIRED_PAYMENT_COLUMNS = ["payment_status", "amount"]

COLUMN_ALIASES = {
    "transaction_id": ["txn_id", "id", "transaction_number", "trans_id"],
    "payment_status": ["status", "payment_state", "txn_status"],
    "amount": ["transaction_amount", "value", "price", "txn_amount"],
    "payment_method": ["method", "pay_method", "payment_type"],
    "bank": ["issuing_bank", "bank_name"],
    "gateway": ["payment_gateway", "pg"],
    "failure_reason": ["error_reason", "decline_reason", "reason"]
}

def normalize_column_names(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, str]]:
    original_cols = list(df.columns)
    column_mapping = {}
    
    # Lowercase & strip
    norm_cols = {c: c.strip().lower().replace(" ", "_") for c in original_cols}
    df = df.rename(columns=norm_cols)
    
    # Map known aliases
    renamed = {}
    for standard_name, aliases in COLUMN_ALIASES.items():
        if standard_name not in df.columns:
            for alias in aliases:
                if alias in df.columns:
                    renamed[alias] = standard_name
                    break
    
    if renamed:
        df = df.rename(columns=renamed)
        
    return df, column_mapping

def validate_dataset(df: pd.DataFrame) -> Tuple[bool, str]:
    if df.empty:
        return False, "Uploaded dataset is empty (0 rows)."
    
    if df.shape[1] < 2:
        return False, f"Dataset must have at least 2 columns. Found {df.shape[1]}."
        
    # Check for mandatory payment status / target column
    missing_req = [col for col in REQUIRED_PAYMENT_COLUMNS if col not in df.columns]
    if missing_req:
        return False, f"Missing essential payment column(s): {', '.join(missing_req)}. Required: {REQUIRED_PAYMENT_COLUMNS}"
        
    return True, "Dataset validation successful."

def load_and_inspect_csv(file_path_or_buffer, max_file_size_mb: float = 100.0) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    if isinstance(file_path_or_buffer, str) and os.path.exists(file_path_or_buffer):
        file_size_mb = os.path.getsize(file_path_or_buffer) / (1024 * 1024)
        if file_size_mb > max_file_size_mb:
            raise ValueError(f"File size ({file_size_mb:.2f} MB) exceeds maximum limit of {max_file_size_mb} MB.")
            
    try:
        df = pd.read_csv(file_path_or_buffer)
    except Exception as e:
        raise ValueError(f"Failed to parse CSV file: {str(e)}")
        
    df, mapping = normalize_column_names(df)
    
    is_valid, msg = validate_dataset(df)
    if not is_valid:
        raise ValueError(msg)
        
    # Ensure transaction_id exists or create synthetic
    if "transaction_id" not in df.columns:
        df["transaction_id"] = [f"TXN_{i+1:06d}" for i in range(len(df))]
        
    # Profile structure
    total_records = len(df)
    total_cols = len(df.columns)
    
    numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
    categorical_cols = [c for c in df.columns if c not in numeric_cols]
    
    missing_by_col = df.isnull().sum().to_dict()
    total_missing = int(df.isnull().sum().sum())
    duplicate_records = int(df.duplicated().sum())
    
    constant_cols = [col for col in df.columns if df[col].nunique(dropna=False) <= 1]
    
    profile = {
        "total_records": total_records,
        "total_columns": total_cols,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "total_missing_values": total_missing,
        "missing_per_column": missing_by_col,
        "duplicate_records": duplicate_records,
        "constant_columns": constant_cols,
        "columns": list(df.columns)
    }
    
    return df, profile
