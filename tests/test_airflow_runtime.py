import ast
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DAG_PATH = PROJECT_ROOT / "dags" / "loan_default_ml_pipeline.py"
COMPOSE_PATH = PROJECT_ROOT / "docker-compose.yaml"
DOCKERFILE_PATH = PROJECT_ROOT / "Dockerfile"


def test_dag_declares_every_pipeline_stage() -> None:
    tree = ast.parse(DAG_PATH.read_text(encoding="utf-8"))
    function_names = {
        node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
    }

    assert {
        "validate_inputs",
        "build_bronze",
        "build_silver",
        "build_feature_store",
        "build_label_store",
        "train_model",
        "backfill_predictions",
        "compute_monitoring",
        "render_charts",
        "validate_outputs",
    }.issubset(function_names)


def test_dag_exposes_parallel_feature_and_label_dependencies() -> None:
    source = DAG_PATH.read_text(encoding="utf-8")

    assert "silver >> [features, labels]" in source
    assert "[features, labels] >> model" in source
    assert "model >> predictions >> monitoring >> charts >> validation" in source


def test_compose_declares_required_airflow_services() -> None:
    source = COMPOSE_PATH.read_text(encoding="utf-8")

    for service in [
        "postgres:",
        "airflow-init:",
        "airflow-api-server:",
        "airflow-scheduler:",
        "airflow-dag-processor:",
    ]:
        assert service in source
    assert "LocalExecutor" in source
    assert "DAGS_ARE_PAUSED_AT_CREATION" in source
    assert "EXECUTION_API_SERVER_URL" in source
    assert "API_AUTH__JWT_SECRET" in source
    assert "airflow db migrate" in source
    assert "Airflow UI: http://localhost:8080" in source


def test_dockerfile_pins_airflow_runtime() -> None:
    source = DOCKERFILE_PATH.read_text(encoding="utf-8")

    assert "apache/airflow:3.1.6-python3.11" in source
    assert "requirements.txt" in source
