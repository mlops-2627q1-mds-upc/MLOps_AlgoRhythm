import runpy
import sys

import pandas as pd
import pytest
import yaml

from src.config import TEST_FILE, TRAIN_FILE
from src.data import split_data


@pytest.fixture
def split_environment(tmp_path, monkeypatch):
    """Create an isolated dataset and configuration."""

    dataset = pd.DataFrame(
        {
            "sample_id": range(100),
            "energy": [0.5] * 100,
            "popularity": range(100),
        }
    )

    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "output"

    dataset.to_csv(input_path, index=False)

    params = {
        "global": {
            "seed": 42,
        },
        "split-data": {
            "train_split": 0.8,
            "test_split": 0.2,
        },
    }

    with open(tmp_path / "params.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(params, f)

    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "split_data.py",
            str(input_path),
            str(output_path),
        ],
    )

    return dataset, output_path


def test_split_data_rejects_invalid_arguments(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["split_data.py"])

    with pytest.raises(SystemExit) as exc_info:
        split_data.main()

    assert exc_info.value.code == 1


def test_split_data_creates_expected_files_and_proportions(
    split_environment,
):
    dataset, output_path = split_environment

    assert not output_path.exists()

    split_data.main()

    train_path = output_path / TRAIN_FILE
    test_path = output_path / TEST_FILE

    assert output_path.is_dir()
    assert train_path.is_file()
    assert test_path.is_file()

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    assert len(train_df) == 80
    assert len(test_df) == 20
    assert len(train_df) + len(test_df) == len(dataset)

    assert list(train_df.columns) == list(dataset.columns)
    assert list(test_df.columns) == list(dataset.columns)


def test_split_data_preserves_records_without_overlap(
    split_environment,
):
    dataset, output_path = split_environment

    split_data.main()

    train_df = pd.read_csv(output_path / TRAIN_FILE)
    test_df = pd.read_csv(output_path / TEST_FILE)

    train_ids = set(train_df["sample_id"])
    test_ids = set(test_df["sample_id"])
    original_ids = set(dataset["sample_id"])

    assert train_ids.isdisjoint(test_ids)
    assert train_ids | test_ids == original_ids

    combined = pd.concat(
        [train_df, test_df],
        ignore_index=True,
    )

    combined = combined.sort_values(
        "sample_id"
    ).reset_index(drop=True)

    pd.testing.assert_frame_equal(combined, dataset)


def test_split_data_is_reproducible_with_same_seed(
    split_environment,
):
    _, output_path = split_environment

    split_data.main()

    first_train = pd.read_csv(output_path / TRAIN_FILE)
    first_test = pd.read_csv(output_path / TEST_FILE)

    split_data.main()

    second_train = pd.read_csv(output_path / TRAIN_FILE)
    second_test = pd.read_csv(output_path / TEST_FILE)

    pd.testing.assert_frame_equal(first_train, second_train)
    pd.testing.assert_frame_equal(first_test, second_test)


def test_split_data_cli_entrypoint(split_environment):
    _, output_path = split_environment

    runpy.run_path(
        split_data.__file__,
        run_name="__main__",
    )

    assert (output_path / TRAIN_FILE).is_file()
    assert (output_path / TEST_FILE).is_file()
