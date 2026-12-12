import pandas as pd
import numpy as np
from typing import Dict, Any, List

SUPPORTED_REASONS = [
    "Gateway Timeout",
    "Authentication Failed",
    "Insufficient Funds",
    "Server Error"
]

def analyze_transaction_failure(row: Dict[str, Any]) -> Dict[str, Any]:
    existing_reason = str(row.get("failure_reason", "")).strip()
    
    gateway_status = str(row.get("gateway_status", "")).upper()
    auth_status = str(row.get("authentication_status", "")).upper()
    network = str(row.get("network_type", "")).upper()
    retry_count = int(row.get("retry_count", 0))
    amount = float(row.get("amount", 0.0))
    hour = int(row.get("transaction_hour", 12)) if row.get("transaction_hour") is not None else 12
    payment_method = str(row.get("payment_method", ""))
    
    supporting_factors = []
    
    # Check if pre-existing valid reason
    if existing_reason in SUPPORTED_REASONS:
        inferred_reason = existing_reason
    else:
        # Diagnostic heuristic
        if gateway_status == "TIMEOUT" or network in ["3G", "4G"] and retry_count >= 1:
            inferred_reason = "Gateway Timeout"
        elif auth_status in ["FAILED", "DECLINED"] or gateway_status == "DECLINED" and amount < 500:
            inferred_reason = "Authentication Failed"
        elif gateway_status == "DECLINED" or amount > 500 and auth_status == "SUCCESS":
            inferred_reason = "Insufficient Funds"
        elif gateway_status == "ERROR":
            inferred_reason = "Server Error"
        else:
            # Fallback based on risk & retry count
            if retry_count >= 2:
                inferred_reason = "Gateway Timeout"
            elif auth_status == "FAILED":
                inferred_reason = "Authentication Failed"
            else:
                inferred_reason = "Server Error"
                
    # Supporting factors generation
    if gateway_status:
        supporting_factors.append(f"Gateway Status: {gateway_status}")
    if auth_status:
        supporting_factors.append(f"Auth Status: {auth_status}")
    if network:
        supporting_factors.append(f"Network: {network}")
    if retry_count > 0:
        supporting_factors.append(f"Previous Retries: {retry_count}")
    if payment_method:
        supporting_factors.append(f"Method: {payment_method}")
    if hour in [22, 23, 0, 1, 2, 3, 4, 5]:
        supporting_factors.append(f"Night Hour ({hour}:00)")

    return {
        "failure_reason": inferred_reason,
        "supporting_factors": supporting_factors
    }

def analyze_batch_failures(df: pd.DataFrame) -> pd.DataFrame:
    df_out = df.copy()
    inferred_reasons = []
    supporting_list = []
    
    for _, row in df_out.iterrows():
        res = analyze_transaction_failure(row.to_dict())
        inferred_reasons.append(res["failure_reason"])
        supporting_list.append("; ".join(res["supporting_factors"]))
        
    df_out["predicted_failure_reason"] = inferred_reasons
    df_out["supporting_factors"] = supporting_list
    return df_out
