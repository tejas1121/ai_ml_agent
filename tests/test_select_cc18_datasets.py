from __future__ import annotations

import yaml

from scripts import select_cc18_datasets


def test_candidate_filter_accepts_binary_small_dataset():
    candidate = select_cc18_datasets._candidate_from_metadata(
        123,
        456,
        "expanded-dataset",
        "Supervised Classification",
        {
            "NumberOfInstances": 1000,
            "NumberOfFeatures": 20,
            "NumberOfClasses": 2,
            "MajorityClassPercentage": 60,
            "MinorityClassPercentage": 40,
            "PercentageOfMissingValues": 2.5,
        },
        ["credit-g"],
    )

    assert candidate is not None
    assert candidate["task_id"] == 123
    assert candidate["dataset_id"] == 456
    assert candidate["rows"] == 1000
    assert candidate["features"] == 20


def test_candidate_filter_excludes_wrong_type_size_and_name():
    base = {
        "NumberOfInstances": 1000,
        "NumberOfFeatures": 20,
        "NumberOfClasses": 2,
    }
    assert select_cc18_datasets._candidate_from_metadata(
        1, 1, "one", "Supervised Regression", base, []
    ) is None
    assert select_cc18_datasets._candidate_from_metadata(
        2, 2, "large", "Supervised Classification",
        {**base, "NumberOfInstances": 20_001}, []
    ) is None
    assert select_cc18_datasets._candidate_from_metadata(
        3, 3, "credit-g", "Supervised Classification", base,
        ["credit-g"],
    ) is None


def test_write_config_has_candidate_yaml_shape(tmp_path):
    candidate = {
        "task_id": 123,
        "dataset_id": 456,
        "name": "expanded-dataset",
        "rows": 1000,
        "features": 20,
        "class_balance": {"major": 60.0, "minor": 40.0},
        "missing_percent": 2.5,
        "estimated_minutes_per_autopilot_run": 3.7,
    }
    path = select_cc18_datasets.write_config(
        [candidate],
        tmp_path / "benchmark_cc18.yaml",
        suite_id=99,
    )

    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert config["openml_suite_id"] == 99
    assert config["constraints"]["max_rows"] == 20_000
    assert config["constraints"]["max_features"] == 500
    assert config["datasets"][0]["task_id"] == 123
