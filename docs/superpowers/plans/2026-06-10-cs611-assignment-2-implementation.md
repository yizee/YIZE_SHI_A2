# CS611 Assignment 2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and verify a Dockerized Airflow pipeline for leakage-safe loan-default training, monthly inference, model monitoring, and a maximum-10-slide PDF slideument.

**Architecture:** Focused Python modules under `src/loan_default_pipeline` implement datamart construction, modelling, inference, monitoring, and output validation. Airflow calls those modules through a thin DAG; all large data moves through mounted Parquet files rather than XCom. Tests enforce point-in-time correctness, temporal splitting, train-only preprocessing, output schemas, and idempotent monthly writes.

**Tech Stack:** Python 3.11, pandas, PyArrow, scikit-learn, Joblib, Matplotlib, Seaborn, Pytest, Apache Airflow, Docker Compose.

---

## File Structure

```text
.
├── dags/
│   └── loan_default_ml_pipeline.py
├── src/loan_default_pipeline/
│   ├── __init__.py
│   ├── config.py
│   ├── io.py
│   ├── validation.py
│   ├── datamart.py
│   ├── features.py
│   ├── labels.py
│   ├── splitting.py
│   ├── modelling.py
│   ├── inference.py
│   ├── monitoring.py
│   ├── charts.py
│   ├── orchestration.py
│   └── cli.py
├── tests/
│   ├── conftest.py
│   ├── test_labels.py
│   ├── test_features.py
│   ├── test_splitting.py
│   ├── test_modelling.py
│   ├── test_inference.py
│   ├── test_monitoring.py
│   ├── test_orchestration.py
│   └── test_dag_import.py
├── scripts/
│   ├── run_pipeline.py
│   ├── validate_submission.py
│   └── build_slideument.py
├── data/
├── datamart/
├── model_bank/
├── monitoring/
├── presentation/
├── Dockerfile
├── docker-compose.yaml
├── requirements.txt
├── pytest.ini
├── .gitignore
├── README.md
└── Readme.txt
```

### Task 1: Project Skeleton and Configuration

**Files:**
- Create: `src/loan_default_pipeline/__init__.py`
- Create: `src/loan_default_pipeline/config.py`
- Create: `src/loan_default_pipeline/io.py`
- Create: `src/loan_default_pipeline/validation.py`
- Create: `tests/conftest.py`
- Create: `tests/test_orchestration.py`
- Create: `pytest.ini`
- Create: `.gitignore`
- Create: `requirements.txt`

- [ ] Write failing tests that assert required input names, temporal boundaries, output directories, and deterministic random seed.
- [ ] Run `pytest tests/test_orchestration.py -v`; expect failure because package modules do not exist.
- [ ] Implement immutable configuration dataclasses and directory creation helpers.
- [ ] Implement raw-input and output-contract validators with actionable exceptions.
- [ ] Run `pytest tests/test_orchestration.py -v`; expect all tests to pass.

### Task 2: Silver Loan Facts and Label Store

**Files:**
- Create: `src/loan_default_pipeline/datamart.py`
- Create: `src/loan_default_pipeline/labels.py`
- Create: `tests/test_labels.py`

- [ ] Write tests for MOB, installments missed, first missed date, DPD, and `30 DPD at MOB6`.
- [ ] Include boundary cases: MOB5 excluded, MOB6 with 0 DPD negative, MOB6 with 29 DPD negative, MOB6 with 30 DPD positive.
- [ ] Run `pytest tests/test_labels.py -v`; expect failure because label functions do not exist.
- [ ] Implement loan cleaning and pure label derivation functions.
- [ ] Implement one-row-per-loan label-store output with `label_observation_date` and `label_definition`.
- [ ] Run `pytest tests/test_labels.py -v`; expect all tests to pass.

### Task 3: Point-in-Time Feature Store

**Files:**
- Create: `src/loan_default_pipeline/features.py`
- Create: `tests/test_features.py`

- [ ] Write tests proving that as-of joins select the latest snapshot on or before application and never select a future row.
- [ ] Write a test proving applications without clickstream remain in the feature store with `has_clickstream = 0`.
- [ ] Write tests for credit-history parsing and financial ratio edge cases.
- [ ] Run `pytest tests/test_features.py -v`; expect failure because feature functions do not exist.
- [ ] Implement source cleaning, application base construction, as-of joins, clickstream aggregation, and model-agnostic feature engineering.
- [ ] Run `pytest tests/test_features.py -v`; expect all tests to pass.
- [ ] Run the datamart build on full source data and verify 12,500 unique feature rows and labels.

### Task 4: Temporal Split and Leakage-Safe Model Pipelines

**Files:**
- Create: `src/loan_default_pipeline/splitting.py`
- Create: `src/loan_default_pipeline/modelling.py`
- Create: `tests/test_splitting.py`
- Create: `tests/test_modelling.py`

- [ ] Write tests for the fixed train/validation/test month boundaries.
- [ ] Write tests that identifiers, dates, labels, and post-application fields are absent from model inputs.
- [ ] Write a test demonstrating preprocessing statistics are learned from training rows only.
- [ ] Run the new tests; expect failure because splitting and modelling functions do not exist.
- [ ] Implement numeric/categorical column discovery and a `ColumnTransformer`.
- [ ] Implement Logistic Regression and HistGradientBoosting candidates with deterministic settings.
- [ ] Implement validation metrics, PR-AUC model selection, recall-constrained F1 threshold selection, and model-bank metadata.
- [ ] Run the new tests; expect all tests to pass.
- [ ] Train on full data and record candidate comparison and champion artefacts.

### Task 5: Monthly Inference and Gold Predictions

**Files:**
- Create: `src/loan_default_pipeline/inference.py`
- Create: `tests/test_inference.py`

- [ ] Write tests for model loading, schema validation, monthly row selection, prediction schema and idempotent partition overwrite.
- [ ] Run `pytest tests/test_inference.py -v`; expect failure.
- [ ] Implement batch scoring and partitioned Parquet output.
- [ ] Backfill October 2024 through January 2025.
- [ ] Verify each eligible application appears once with probability, class, threshold and model version.

### Task 6: Performance and Stability Monitoring

**Files:**
- Create: `src/loan_default_pipeline/monitoring.py`
- Create: `src/loan_default_pipeline/charts.py`
- Create: `tests/test_monitoring.py`

- [ ] Write tests for PSI identity, shifted distributions, missing-rate deltas, single-class metric handling and monthly output schema.
- [ ] Run `pytest tests/test_monitoring.py -v`; expect failure.
- [ ] Implement reference bins from training data, monthly PSI, performance metrics and tidy monitoring records.
- [ ] Implement four deterministic PNG charts: performance, rates, prediction PSI and feature PSI heatmap.
- [ ] Run tests and generate charts from actual backfill outputs.

### Task 7: End-to-End Orchestration and CLI

**Files:**
- Create: `src/loan_default_pipeline/orchestration.py`
- Create: `src/loan_default_pipeline/cli.py`
- Create: `scripts/run_pipeline.py`
- Modify: `tests/test_orchestration.py`

- [ ] Write tests for stage order, failure propagation and final output validation.
- [ ] Implement idempotent stage entry points and full-pipeline command.
- [ ] Run all pipeline stages locally against the supplied data.
- [ ] Verify all required artefacts and schemas with `scripts/run_pipeline.py`.

### Task 8: Airflow DAG

**Files:**
- Create: `dags/loan_default_ml_pipeline.py`
- Create: `tests/test_dag_import.py`

- [ ] Write a DAG import test and assertions for required task IDs and dependencies.
- [ ] Run the test; expect failure because the DAG does not exist.
- [ ] Implement a thin TaskFlow DAG with retries, mounted-path configuration and no dataframe XComs.
- [ ] Run DAG import tests and Airflow's DAG-list command.

### Task 9: Docker Compose Runtime

**Files:**
- Create: `Dockerfile`
- Create: `docker-compose.yaml`
- Create: `.env.example`
- Modify: `requirements.txt`

- [ ] Pin an Airflow-compatible Python dependency set.
- [ ] Build an Airflow image that installs project dependencies and copies source code.
- [ ] Configure database initialization, administrator creation, webserver, scheduler, health checks and mounted artefact directories.
- [ ] Run `docker-compose config`.
- [ ] Run `docker-compose build`.
- [ ] Run `docker-compose up -d`, verify UI health at port 8080, trigger the DAG and wait for completion.
- [ ] Run `docker-compose down` without deleting generated project artefacts.

### Task 10: Documentation and Submission Validation

**Files:**
- Create: `README.md`
- Create: `Readme.txt`
- Create: `scripts/validate_submission.py`

- [ ] Document architecture, labels, leakage controls, exact commands, output locations, Airflow credentials, model governance and troubleshooting.
- [ ] Keep `Readme.txt` to exactly one GitHub URL after the repository is created.
- [ ] Implement submission validation for required files, nonempty artefacts, slide count and ZIP structure.
- [ ] Execute the validator against a clean submission staging directory.

### Task 11: Maximum-10-Slide Slideument

**Files:**
- Create: `scripts/build_slideument.py`
- Create: `presentation/CS611_Assignment_2.pptx`
- Create: `presentation/CS611_Assignment_2.pdf`

- [ ] Build the 10-slide narrative specified in the approved design.
- [ ] Use actual candidate metrics and actual monitoring charts from the pipeline.
- [ ] Render slides to images and inspect every slide for clipping, overlap, unreadable text and unsupported claims.
- [ ] Iterate until visual QA passes.
- [ ] Export the final PDF and verify the page count is at most 10.

### Task 12: Final End-to-End Audit and Packaging

**Files:**
- Create: `outputs/CS611_Assignment_2_Submission.zip`
- Create: `outputs/CS611_Assignment_2_Presentation.pdf`

- [ ] Run the complete unit and integration test suite.
- [ ] Rebuild and start Docker Compose from the exact staging directory.
- [ ] Trigger the complete Airflow DAG and verify every task succeeds.
- [ ] Audit every assignment requirement against generated evidence.
- [ ] Create the final ZIP with code, data, datamart and one-line `Readme.txt`.
- [ ] Run the submission validator on the ZIP.
- [ ] Deliver the ZIP and presentation PDF.

