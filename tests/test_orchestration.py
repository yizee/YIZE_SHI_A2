from pathlib import Path

import pytest

from loan_default_pipeline.config import PipelineConfig
from loan_default_pipeline.io import ensure_output_directories
from loan_default_pipeline.validation import InputValidationError, validate_raw_inputs


EXPECTED_RAW_FILES = {
    "feature_clickstream.csv",
    "features_attributes.csv",
    "features_financials.csv",
    "lms_loan_daily.csv",
}


def test_config_uses_reproducible_defaults(project_root: Path) -> None:
    config = PipelineConfig(project_root=project_root)

    assert config.random_seed == 42
    assert set(config.raw_files.values()) == EXPECTED_RAW_FILES
    assert config.train_end == "2024-06-30"
    assert config.validation_start == "2024-07-01"
    assert config.validation_end == "2024-09-30"
    assert config.test_start == "2024-10-01"
    assert config.test_end == "2025-01-31"


def test_ensure_output_directories_creates_pipeline_contract(
    project_root: Path,
) -> None:
    config = PipelineConfig(project_root=project_root)

    ensure_output_directories(config)

    expected_directories = {
        config.bronze_dir,
        config.silver_dir,
        config.gold_dir,
        config.model_bank_dir,
        config.monitoring_dir,
        config.monitoring_charts_dir,
        config.presentation_dir,
    }
    assert all(path.is_dir() for path in expected_directories)


def test_validate_raw_inputs_reports_every_missing_file(project_root: Path) -> None:
    config = PipelineConfig(project_root=project_root)
    config.data_dir.mkdir(parents=True)
    (config.data_dir / "feature_clickstream.csv").write_text(
        "Customer_ID,snapshot_date\nCUS_1,2024-01-01\n",
        encoding="utf-8",
    )

    with pytest.raises(InputValidationError) as error:
        validate_raw_inputs(config)

    message = str(error.value)
    assert "features_attributes.csv" in message
    assert "features_financials.csv" in message
    assert "lms_loan_daily.csv" in message
    assert "feature_clickstream.csv" not in message


def test_validate_raw_inputs_returns_named_paths(project_root: Path) -> None:
    config = PipelineConfig(project_root=project_root)
    config.data_dir.mkdir(parents=True)
    for filename in EXPECTED_RAW_FILES:
        (config.data_dir / filename).write_text("header\n", encoding="utf-8")

    paths = validate_raw_inputs(config)

    assert set(paths) == set(config.raw_files)
    assert {path.name for path in paths.values()} == EXPECTED_RAW_FILES

