import pandas as pd
import numpy as np
from typing import Dict, Any

def profile_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    total_records = int(len(df))
    total_columns = int(len(df.columns))
    
    numeric_df = df.select_dtypes(include=[np.number])
    categorical_df = df.drop(columns=list(numeric_df.columns))
    
    numeric_cols = list(numeric_df.columns)
    categorical_cols = list(categorical_df.columns)
    
    missing_by_col = {col: int(df[col].isnull().sum()) for col in df.columns}
    total_missing = int(df.isnull().sum().sum())
    duplicate_records = int(df.duplicated().sum())
    
    unique_counts = {col: int(df[col].nunique()) for col in df.columns}
    
    # Descriptive statistics for numeric
    desc_stats = {}
    if not numeric_df.empty:
        stats = numeric_df.describe().to_dict()
        for col, s in stats.items():
            desc_stats[col] = {k: float(v) if pd.notnull(v) else 0.0 for k, v in s.items()}
            
    # Payment status metrics
    payment_status_dist = {}
    success_rate = 0.0
    failure_rate = 0.0
    
    if "payment_status" in df.columns:
        counts = df["payment_status"].value_counts().to_dict()
        payment_status_dist = {str(k): int(v) for k, v in counts.items()}
        
        # Normalize status string matching
        failed_count = sum(v for k, v in payment_status_dist.items() if str(k).lower() in ["failed", "fail", "0", "false"])
        success_count = sum(v for k, v in payment_status_dist.items() if str(k).lower() in ["success", "succeeded", "1", "true"])
        
        if total_records > 0:
            failure_rate = round((failed_count / total_records) * 100.0, 2)
            success_rate = round((success_count / total_records) * 100.0, 2)
            
    # Failure reason distribution
    failure_reason_dist = {}
    if "failure_reason" in df.columns:
        # Filter out None / Success / NaN
        failed_rows = df[df["payment_status"].astype(str).str.lower().isin(["failed", "fail", "0", "false"])]
        if not failed_rows.empty and "failure_reason" in failed_rows.columns:
            reasons = failed_rows["failure_reason"].dropna().value_counts().to_dict()
            failure_reason_dist = {str(k): int(v) for k, v in reasons.items() if str(k).lower() not in ["none", "nan", "success"]}

    # Breakdown helpers
    def get_breakdown(group_col: str):
        if group_col not in df.columns or "payment_status" not in df.columns:
            return {}
        try:
            cross = pd.crosstab(df[group_col].fillna("Unknown"), df["payment_status"]).to_dict()
            # Convert keys/values to standard python types
            res = {}
            for status_val, group_dict in cross.items():
                res[str(status_val)] = {str(g_k): int(g_v) for g_k, g_v in group_dict.items()}
            return res
        except Exception:
            return {}

    failures_by_method = get_breakdown("payment_method")
    failures_by_bank = get_breakdown("bank")
    failures_by_gateway = get_breakdown("gateway")
    failures_by_network = get_breakdown("network_type")
    
    # Amount summary
    amount_summary = {}
    if "amount" in df.columns:
        amount_summary = {
            "total_volume": float(df["amount"].sum()),
            "avg_amount": float(df["amount"].mean()),
            "min_amount": float(df["amount"].min()),
            "max_amount": float(df["amount"].max()),
            "median_amount": float(df["amount"].median())
        }
        
    return {
        "total_records": total_records,
        "total_columns": total_columns,
        "missing_values": total_missing,
        "missing_by_column": missing_by_col,
        "duplicate_records": duplicate_records,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "unique_counts": unique_counts,
        "descriptive_statistics": desc_stats,
        "payment_status_distribution": payment_status_dist,
        "success_rate": success_rate,
        "failure_rate": failure_rate,
        "failure_reason_distribution": failure_reason_dist,
        "failures_by_payment_method": failures_by_method,
        "failures_by_bank": failures_by_bank,
        "failures_by_gateway": failures_by_gateway,
        "failures_by_network": failures_by_network,
        "amount_summary": amount_summary
    }
