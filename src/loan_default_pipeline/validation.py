from pathlib import Path

from loan_default_pipeline.config import PipelineConfig


class InputValidationError(ValueError):
    """Raised when required pipeline source data is unavailable."""


def validate_raw_inputs(config: PipelineConfig) -> dict[str, Path]:
    paths = {
        source_name: config.data_dir / filename
        for source_name, filename in config.raw_files.items()
    }
    missing = [path.name for path in paths.values() if not path.is_file()]
    if missing:
        formatted = ", ".join(sorted(missing))
        raise InputValidationError(
            f"Missing required raw input files in {config.data_dir}: {formatted}"
        )
    return paths

