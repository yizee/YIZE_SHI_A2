import argparse
import json
from pathlib import Path
from typing import Any

from loan_default_pipeline.config import PipelineConfig
from loan_default_pipeline.orchestration import (
    DEFAULT_STAGE_FUNCTIONS,
    PIPELINE_STAGE_ORDER,
    run_full_pipeline,
)


def _json_default(value: Any) -> str:
    return str(value)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the CS611 loan-default ML pipeline."
    )
    parser.add_argument(
        "stage",
        choices=["all", *PIPELINE_STAGE_ORDER],
        nargs="?",
        default="all",
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
    )
    args = parser.parse_args()
    config = PipelineConfig(project_root=args.project_root.resolve())
    if args.stage == "all":
        result = run_full_pipeline(config)
    else:
        result = DEFAULT_STAGE_FUNCTIONS[args.stage](config)
    print(json.dumps(result, indent=2, default=_json_default))


if __name__ == "__main__":
    main()
