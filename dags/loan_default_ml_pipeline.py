import os
from pathlib import Path

import pendulum
from airflow.sdk import dag, task

from loan_default_pipeline.config import PipelineConfig
from loan_default_pipeline.orchestration import (
    stage_backfill_predictions,
    stage_build_bronze,
    stage_build_feature_store,
    stage_build_label_store,
    stage_build_silver,
    stage_compute_monitoring,
    stage_render_charts,
    stage_train_model,
    stage_validate_inputs,
    stage_validate_outputs,
)


PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", "/opt/airflow/project"))


def pipeline_config() -> PipelineConfig:
    return PipelineConfig(project_root=PROJECT_ROOT)


@dag(
    dag_id="loan_default_ml_pipeline",
    description="Leakage-safe loan-default training and monitoring pipeline",
    schedule=None,
    start_date=pendulum.datetime(2025, 1, 1, tz="UTC"),
    catchup=False,
    default_args={"retries": 1},
    tags=["cs611", "machine-learning"],
)
def loan_default_ml_pipeline():
    @task
    def validate_inputs():
        return stage_validate_inputs(pipeline_config())

    @task
    def build_bronze():
        return stage_build_bronze(pipeline_config())

    @task
    def build_silver():
        return stage_build_silver(pipeline_config())

    @task
    def build_feature_store():
        return stage_build_feature_store(pipeline_config())

    @task
    def build_label_store():
        return stage_build_label_store(pipeline_config())

    @task
    def train_model():
        return stage_train_model(pipeline_config())

    @task
    def backfill_predictions():
        return stage_backfill_predictions(pipeline_config())

    @task
    def compute_monitoring():
        return stage_compute_monitoring(pipeline_config())

    @task
    def render_charts():
        return stage_render_charts(pipeline_config())

    @task
    def validate_outputs():
        return stage_validate_outputs(pipeline_config())

    raw_inputs = validate_inputs()
    bronze = build_bronze()
    silver = build_silver()
    features = build_feature_store()
    labels = build_label_store()
    model = train_model()
    predictions = backfill_predictions()
    monitoring = compute_monitoring()
    charts = render_charts()
    validation = validate_outputs()

    raw_inputs >> bronze >> silver
    silver >> [features, labels]
    [features, labels] >> model
    model >> predictions >> monitoring >> charts >> validation


loan_default_ml_pipeline()
