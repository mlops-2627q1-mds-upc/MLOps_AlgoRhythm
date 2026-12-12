import runpy
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

from src.config import TEST_FILE, TRAIN_FILE
from src.data import preprocess, featurize


def test_preprocess_invalid_arguments(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["preprocess.py"])

    with pytest.raises(SystemExit) as exc_info:
        preprocess.main()

    assert exc_info.value.code == 1


def test_preprocess_pipeline(tmp_path, monkeypatch):
    # Create a dataset with normal records.
    dataset = pd.DataFrame(
        {
            "track_id": [f"track_{i}" for i in range(20)],
            "explicit": [False, True] * 10,
            "energy": [0.5] * 20,
            "popularity": range(20),
            "empty_column": [np.nan] * 20,
        }
    )

    # Add an outlier.
    outlier = dataset.iloc[[0]].copy()
    outlier["track_id"] = "outlier"
    outlier["energy"] = 100.0

    # Add a record with a missing target.
    missing_target = dataset.iloc[[1]].copy()
    missing_target["track_id"] = "missing_target"
    missing_target["popularity"] = np.nan

    # Add an exact duplicate and a duplicate with a different ID.
    duplicate = dataset.iloc[[2]].copy()
    duplicate_id = dataset.iloc[[3]].copy()
    duplicate_id["track_id"] = "different_id"

    raw = pd.concat(
        [
            dataset,
            outlier,
            missing_target,
            duplicate,
            duplicate_id,
        ],
        ignore_index=True,
    )

    input_path = tmp_path / "raw.csv"
    intermediate_path = tmp_path / "intermediate.csv"
    output_path = tmp_path / "preprocessed.csv"

    raw.to_csv(input_path, index=False)

    params = {
        "global": {
            "target": "popularity",
        },
        "preprocess": {
            "outlier_cols": ["energy"],
            "z_threshold": 3.0,
            "missing_drop_threshold": 0.5,
            "cols_to_drop": ["track_id"],
        },
    }

    with open(tmp_path / "params.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(params, f)

    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "preprocess.py",
            str(input_path),
            str(intermediate_path),
            str(output_path),
        ],
    )

    # Execute the complete preprocessing entrypoint.
    runpy.run_path(
        preprocess.__file__,
        run_name="__main__",
    )

    assert intermediate_path.is_file()
    assert output_path.is_file()

    intermediate = pd.read_csv(intermediate_path)
    result = pd.read_csv(output_path)

    # Missing targets and duplicates are removed.
    assert len(intermediate) == 21
    assert intermediate["popularity"].notna().all()
    assert not intermediate.duplicated().any()

    # Uninformative and empty columns are removed.
    assert "track_id" not in result.columns
    assert "empty_column" not in result.columns

    # Boolean values are converted to integers.
    assert pd.api.types.is_integer_dtype(result["explicit"])
    assert set(result["explicit"]) == {0, 1}

    # The outlier exists before validation but not afterwards.
    assert intermediate["energy"].max() == 100.0
    assert result["energy"].max() == 0.5

    # All original valid records are preserved.
    assert len(result) == 20
    assert result["popularity"].tolist() == list(range(20))


def test_featurize_invalid_arguments(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["featurize.py"])

    with pytest.raises(SystemExit) as exc_info:
        featurize.main()

    assert exc_info.value.code == 1


def test_featurize_pipeline(tmp_path, monkeypatch):
    input_path = tmp_path / "input"
    output_path = tmp_path / "output"

    input_path.mkdir()

    train = pd.DataFrame(
        {
            "energy": [0.2, 0.4, 0.6, np.nan],
            "track_genre": ["pop", "rock", "pop", None],
            "popularity": [10, 20, 30, 40],
        }
    )

    test = pd.DataFrame(
        {
            "energy": [0.9, np.nan, 0.8],
            "track_genre": ["rock", None, "unknown"],
            "popularity": [50, 60, 70],
        }
    )

    train.to_csv(input_path / TRAIN_FILE, index=False)
    test.to_csv(input_path / TEST_FILE, index=False)

    params = {
        "global": {
            "target": "popularity",
        },
        "featurize": {
            "categorical_max_unique": 2,
            "skew_threshold": 1.0,
            "categorical_col": "track_genre",
            "one_hot_prefix": "genre",
        },
    }

    with open(tmp_path / "params.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(params, f)

    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "featurize.py",
            str(input_path),
            str(output_path),
        ],
    )

    # Execute the complete feature engineering entrypoint.
    runpy.run_path(
        featurize.__file__,
        run_name="__main__",
    )

    assert output_path.is_dir()
    assert (output_path / TRAIN_FILE).is_file()
    assert (output_path / TEST_FILE).is_file()

    train_result = pd.read_csv(output_path / TRAIN_FILE)
    test_result = pd.read_csv(output_path / TEST_FILE)

    # Preserve the number of records.
    assert len(train_result) == len(train)
    assert len(test_result) == len(test)

    # Both datasets must have the same feature schema.
    expected_columns = [
        "energy",
        "popularity",
        "genre_pop",
        "genre_rock",
    ]

    assert list(train_result.columns) == expected_columns
    assert list(test_result.columns) == expected_columns

    # Missing numeric values use statistics from train only.
    assert train_result.loc[3, "energy"] == pytest.approx(0.4)
    assert test_result.loc[1, "energy"] == pytest.approx(0.4)

    # Missing categorical values use the training mode.
    assert train_result.loc[3, "genre_pop"] == 1
    assert test_result.loc[1, "genre_pop"] == 1

    # Categories unseen during training are encoded as zeros.
    assert test_result.loc[2, "genre_pop"] == 0
    assert test_result.loc[2, "genre_rock"] == 0
    assert "genre_unknown" not in test_result.columns

    # No missing values remain in these datasets.
    assert not train_result.isna().any().any()
    assert not test_result.isna().any().any()

    # Target values are preserved.
    assert train_result["popularity"].tolist() == [10, 20, 30, 40]
    assert test_result["popularity"].tolist() == [50, 60, 70]
