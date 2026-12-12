import pytest
import pandas as pd
import numpy as np
from backend.pipeline.ingestion import load_and_inspect_csv, validate_dataset, normalize_column_names

def test_normalize_column_names():
    df = pd.DataFrame({"Txn ID ": [1], "Status": ["Failed"], "Transaction Amount": [100.0]})
    norm_df, _ = normalize_column_names(df)
    assert "transaction_id" in norm_df.columns
    assert "payment_status" in norm_df.columns
    assert "amount" in norm_df.columns

def test_validate_dataset_valid():
    df = pd.DataFrame({"payment_status": ["Success", "Failed"], "amount": [50.0, 100.0]})
    is_valid, msg = validate_dataset(df)
    assert is_valid is True

def test_validate_dataset_missing_columns():
    df = pd.DataFrame({"col_a": [1, 2], "col_b": [3, 4]})
    is_valid, msg = validate_dataset(df)
    assert is_valid is False
    assert "Missing essential payment column" in msg
