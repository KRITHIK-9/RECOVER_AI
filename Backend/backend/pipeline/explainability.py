import os
import joblib
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional

MODEL_SAVE_DIR = os.getenv("RECOVERAI_MODEL_DIR") or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
PIPELINE_PATH = os.path.join(MODEL_SAVE_DIR, "best_model_pipeline.joblib")

_CACHED_MODEL_BUNDLE = None

def get_model_bundle():
    global _CACHED_MODEL_BUNDLE
    if _CACHED_MODEL_BUNDLE is not None:
        return _CACHED_MODEL_BUNDLE
    if os.path.exists(PIPELINE_PATH):
        try:
            _CACHED_MODEL_BUNDLE = joblib.load(PIPELINE_PATH)
            return _CACHED_MODEL_BUNDLE
        except Exception:
            return None
    return None

def compute_rule_based_contributing_factors(row: Dict[str, Any]) -> List[str]:
    factors = []
    
    gateway_status = str(row.get("gateway_status", "")).upper()
    auth_status = str(row.get("authentication_status", "")).upper()
    network = str(row.get("network_type", "")).upper()
    retry_count = int(row.get("retry_count", 0))
    amount = float(row.get("amount", 0.0))
    hour = int(row.get("transaction_hour", 12)) if row.get("transaction_hour") is not None else 12
    payment_method = str(row.get("payment_method", ""))
    
    if gateway_status in ["TIMEOUT", "DECLINED", "ERROR"]:
        factors.append(f"Gateway Status: {gateway_status}")
        
    if auth_status in ["FAILED", "DECLINED", "TIMED_OUT"]:
        factors.append(f"Auth Status: {auth_status}")
        
    if retry_count > 0:
        factors.append(f"Retry Count: {retry_count}")
        
    if network in ["3G", "4G"]:
        factors.append(f"Network: {network}")
        
    if hour in [22, 23, 0, 1, 2, 3, 4, 5]:
        factors.append(f"Transaction Hour: {hour:02d}:00 (Night Hour)")
        
    if amount > 500.0:
        factors.append(f"Amount: ${amount:.2f} (High Value)")
        
    if payment_method in ["NetBanking", "Debit Card"] and gateway_status != "SUCCESS":
        factors.append(f"Method: {payment_method}")
        
    if not factors:
        if str(row.get("risk_level", "")).upper() == "HIGH":
            factors.append("Composite Failure Risk Threshold Exceeded")
        else:
            factors.append("Standard Low Risk Parameters")
            
    return factors

def compute_model_based_contributions(row_dict: Dict[str, Any], bundle: Optional[Dict[str, Any]] = None) -> List[str]:
    if bundle is None:
        bundle = get_model_bundle()
        
    if not bundle or "pipeline" not in bundle:
        return compute_rule_based_contributing_factors(row_dict)
        
    pipeline = bundle["pipeline"]
    feature_names = bundle.get("feature_names", [])
    
    if not hasattr(pipeline, "named_steps") or "preprocessor" not in pipeline.named_steps or "classifier" not in pipeline.named_steps:
        return compute_rule_based_contributing_factors(row_dict)
        
    try:
        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]
        
        from backend.pipeline.prediction import build_feature_matrix
        row_df_subset = build_feature_matrix(pd.DataFrame([row_dict]), bundle)
        X_trans = preprocessor.transform(row_df_subset)
        if hasattr(X_trans, "toarray"):
            X_trans = X_trans.toarray()
            
        trans_feature_names = preprocessor.get_feature_names_out()
        
        if hasattr(classifier, "coef_"):
            weights = classifier.coef_[0]
            scores = X_trans[0] * weights
        elif hasattr(classifier, "feature_importances_"):
            importances = classifier.feature_importances_
            scores = np.abs(X_trans[0]) * importances
        else:
            scores = np.abs(X_trans[0])
            
        scored_features = []
        for name, score in zip(trans_feature_names, scores):
            if score > 0.001:
                clean_name = name
                if clean_name.startswith("cat__"):
                    clean_name = clean_name.replace("cat__", "")
                    parts = clean_name.split("_", 1) if "_" in clean_name else [clean_name, ""]
                    feature_title = parts[0].replace("_", " ").title()
                    feature_val = parts[1] if len(parts) > 1 else ""
                    formatted = f"{feature_title}: {feature_val}" if feature_val else feature_title
                elif clean_name.startswith("num__"):
                    clean_name = clean_name.replace("num__", "")
                    feature_title = clean_name.replace("_", " ").title()
                    raw_val = row_dict.get(clean_name, "")
                    formatted = f"{feature_title}: {raw_val}"
                else:
                    formatted = clean_name
                    
                scored_features.append((formatted, float(score)))
                
        scored_features.sort(key=lambda x: x[1], reverse=True)
        top_factors = [f"{item[0]} (Weight: {item[1]:.2f})" for item in scored_features[:4]]
        return top_factors if top_factors else compute_rule_based_contributing_factors(row_dict)
    except Exception:
        return compute_rule_based_contributing_factors(row_dict)

def compute_contributing_factors(row: Dict[str, Any]) -> List[str]:
    return compute_model_based_contributions(row)

def add_explainability_batch(df: pd.DataFrame) -> pd.DataFrame:
    df_out = df.copy()
    bundle = get_model_bundle()
    
    if not bundle or "pipeline" not in bundle:
        df_out["contributing_factors"] = [compute_rule_based_contributing_factors(r.to_dict()) for _, r in df_out.iterrows()]
        return df_out
        
    try:
        pipeline = bundle["pipeline"]
        feature_names = bundle.get("feature_names", [])
        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]
        
        from backend.pipeline.prediction import build_feature_matrix
        df_subset = build_feature_matrix(df_out, bundle)
        X_trans = preprocessor.transform(df_subset)
        if hasattr(X_trans, "toarray"):
            X_trans = X_trans.toarray()
            
        trans_feature_names = preprocessor.get_feature_names_out()
        
        if hasattr(classifier, "coef_"):
            weights = classifier.coef_[0]
            scores_matrix = X_trans * weights
        elif hasattr(classifier, "feature_importances_"):
            importances = classifier.feature_importances_
            scores_matrix = np.abs(X_trans) * importances
        else:
            scores_matrix = np.abs(X_trans)
            
        all_factors = []
        for i in range(len(df_out)):
            row_scores = scores_matrix[i]
            scored_features = []
            for name, score in zip(trans_feature_names, row_scores):
                if score > 0.001:
                    clean_name = name
                    if clean_name.startswith("cat__"):
                        clean_name = clean_name.replace("cat__", "")
                        parts = clean_name.split("_", 1) if "_" in clean_name else [clean_name, ""]
                        feature_title = parts[0].replace("_", " ").title()
                        feature_val = parts[1] if len(parts) > 1 else ""
                        formatted = f"{feature_title}: {feature_val}" if feature_val else feature_title
                    elif clean_name.startswith("num__"):
                        clean_name = clean_name.replace("num__", "")
                        feature_title = clean_name.replace("_", " ").title()
                        raw_val = df_subset.iloc[i].get(clean_name, "")
                        formatted = f"{feature_title}: {raw_val}"
                    else:
                        formatted = clean_name
                    scored_features.append((formatted, float(score)))
                    
            scored_features.sort(key=lambda x: x[1], reverse=True)
            top_factors = [f"{item[0]} (Weight: {item[1]:.2f})" for item in scored_features[:4]]
            if not top_factors:
                top_factors = compute_rule_based_contributing_factors(df_out.iloc[i].to_dict())
            all_factors.append(top_factors)
            
        df_out["contributing_factors"] = all_factors
        return df_out
        
    except Exception:
        df_out["contributing_factors"] = [compute_rule_based_contributing_factors(r.to_dict()) for _, r in df_out.iterrows()]
        return df_out
