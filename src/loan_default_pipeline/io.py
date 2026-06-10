from pathlib import Path

from loan_default_pipeline.config import PipelineConfig


def ensure_output_directories(config: PipelineConfig) -> tuple[Path, ...]:
    directories = (
        config.bronze_dir,
        config.silver_dir,
        config.gold_dir,
        config.model_bank_dir,
        config.monitoring_dir,
        config.monitoring_charts_dir,
        config.presentation_dir,
    )
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    return directories

