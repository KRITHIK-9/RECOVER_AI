import numpy as np
import pandas as pd

from backend.pipeline.preprocessing import select_feature_columns, encode_target


def test_post_outcome_fields_are_excluded(trained_report):
    excluded = {r["column"] for r in trained_report["leakage_report"]}
    assert {"gateway_status", "authentication_status"} <= excluded
    assert "gateway_status" not in trained_report["features_used"]
    assert "authentication_status" not in trained_report["features_used"]


def test_model_is_not_suspiciously_perfect(trained_report):
    m = trained_report["metrics"]
    assert m["accuracy"] < 0.99 and m["roc_auc"] < 0.99
    for key in ("precision", "recall", "f1_score", "roc_auc", "pr_auc", "confusion_matrix"):
        assert key in m


def test_automatic_leakage_detector_catches_label_copy():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"payment_status": rng.choice(["Failed", "Success"], 500),
                       "amount": rng.uniform(5, 500, 500)})
    df["label_copy"] = df["payment_status"].map({"Failed": "X", "Success": "Y"})
    y = encode_target(df)
    kept, report = select_feature_columns(df, y)
    assert "label_copy" not in kept and "amount" in kept
    assert any(r["column"] == "label_copy" and r["rule"] == "automatic detector" for r in report)


def test_prediction_uses_training_statistics(trained_report, small_df):
    from backend.pipeline.prediction import predict_transactions
    one = predict_transactions(small_df.head(1))
    many = predict_transactions(small_df.head(50))
    # the first row's score must not depend on which other rows are scored with it
    assert abs(one["failure_probability"].iloc[0] - many["failure_probability"].iloc[0]) < 1e-9
