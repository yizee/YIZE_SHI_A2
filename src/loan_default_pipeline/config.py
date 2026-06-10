from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Mapping


DEFAULT_RAW_FILES = MappingProxyType(
    {
        "clickstream": "feature_clickstream.csv",
        "attributes": "features_attributes.csv",
        "financials": "features_financials.csv",
        "loans": "lms_loan_daily.csv",
    }
)


@dataclass(frozen=True)
class PipelineConfig:
    project_root: Path
    random_seed: int = 42
    train_end: str = "2024-06-30"
    validation_start: str = "2024-07-01"
    validation_end: str = "2024-09-30"
    test_start: str = "2024-10-01"
    test_end: str = "2025-01-31"
    raw_files: Mapping[str, str] = field(
        default_factory=lambda: DEFAULT_RAW_FILES
    )

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def datamart_dir(self) -> Path:
        return self.project_root / "datamart"

    @property
    def bronze_dir(self) -> Path:
        return self.datamart_dir / "bronze"

    @property
    def silver_dir(self) -> Path:
        return self.datamart_dir / "silver"

    @property
    def gold_dir(self) -> Path:
        return self.datamart_dir / "gold"

    @property
    def model_bank_dir(self) -> Path:
        return self.project_root / "model_bank"

    @property
    def monitoring_dir(self) -> Path:
        return self.project_root / "monitoring"

    @property
    def monitoring_charts_dir(self) -> Path:
        return self.monitoring_dir / "charts"

    @property
    def presentation_dir(self) -> Path:
        return self.project_root / "presentation"

