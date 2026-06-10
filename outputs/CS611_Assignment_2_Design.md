# CS611 Assignment 2 ML Pipeline Design

## 1. Goal

Build a reproducible batch machine learning pipeline that predicts loan default
at application time. The submitted project must start with Docker Compose,
expose an Airflow UI, run the complete pipeline through an Airflow DAG, store
model and gold-table artefacts, monitor performance and stability over time,
and support a corporate-quality PDF slideument of at most 10 slides.

## 2. Scope and Design Decisions

The project will extend the user's Assignment 1 design rather than directly
copying one of the supplied classmate implementations.

- Use the four supplied raw CSV files. The files in the user's Assignment 1 and
  Assignment 2 have identical SHA-256 hashes, so there is no data-source
  difference to resolve.
- Preserve the user's point-in-time `as-of` feature logic: only feature
  snapshots on or before the loan application date may be used.
- Adopt the course examples' outcome definition: default is `30 DPD at MOB6`.
- Use pandas and scikit-learn for modelling and monitoring. The data volume is
  small enough for this approach and it avoids adding Spark and Java failure
  modes to the Airflow image.
- Use Parquet for intermediate and gold tables, JSON for metadata and metrics,
  Joblib for model artefacts, and PNG for monitoring charts.
- Use Airflow for orchestration, retry behaviour, scheduling and backfill.
- Use a single Docker Compose command as the assessor-facing entry point.

## 3. Source Data

| Source | Rows | Time coverage | Role |
|---|---:|---|---|
| `features_attributes.csv` | 12,500 | Jan 2023 to Jan 2025 | Applicant profile |
| `features_financials.csv` | 12,500 | Jan 2023 to Jan 2025 | Credit and financial features |
| `feature_clickstream.csv` | 215,376 | Jan 2023 to Dec 2024 | Behavioural features |
| `lms_loan_daily.csv` | 137,500 | Jan 2023 to Nov 2025 | Loan facts and future outcomes |

There are 12,500 applications. Attributes and financials cover all applicants.
Clickstream covers 8,974 applicants, so clickstream absence must not remove the
remaining 3,526 applications.

## 4. Prediction Unit and Time Semantics

The prediction unit is one `loan_id` at `loan_start_date`.

For each application:

- `feature_snapshot_date` must be less than or equal to `loan_start_date`.
- Attributes and financials use the latest available snapshot on or before the
  application date.
- Clickstream uses only observations on or before the application date.
- The default label is observed six months after origination.
- Loan repayment fields after origination are outcome data and cannot be model
  features.

The label rule is:

```text
mob = months between snapshot_date and loan_start_date
installments_missed = ceil(overdue_amt / due_amt)
first_missed_date = snapshot_date shifted back by installments_missed months
dpd = snapshot_date - first_missed_date when overdue_amt > 0, otherwise 0
default_label = 1 when mob == 6 and dpd >= 30, otherwise 0
```

The dataset contains 3,602 defaults out of 12,500 applications, a prevalence of
28.82%.

## 5. Datamart Design

### Bronze

Bronze preserves each CSV with standardized lower-case column names, parsed
snapshot dates, source filename and ingestion timestamp. It does not impute or
derive modelling values.

### Silver

Silver applies source-specific schema enforcement and validity checks:

- Attributes: remove PII from downstream feature tables, validate age, normalize
  occupation and retain missing values.
- Financials: clean numeric strings, normalize categorical missing markers,
  parse credit-history age, and retain raw valid columns needed for feature
  engineering.
- Clickstream: cast `fe_1` to `fe_20` to numeric and enforce unique
  customer-snapshot keys.
- Loans: parse dates and numeric values, derive MOB, missed instalments,
  first-missed date and DPD.

### Gold

The datamart will contain:

- `gold/label_store`: one row per loan with MOB6 label and label observation
  date.
- `gold/feature_store`: one point-in-time-correct row per loan.
- `gold/model_predictions`: monthly prediction partitions containing loan ID,
  application date, probability, predicted class, threshold and model version.
- `gold/model_monitoring`: monthly performance and stability metrics.

Gold feature data remains model-agnostic. Imputation, scaling and one-hot
encoding are not fitted in the datamart; they are fitted inside the
scikit-learn pipeline using training data only.

## 6. Feature Set

The first production-ready feature set will be deliberately compact and
explainable.

- Application: loan amount and tenure.
- Profile: validated age and occupation.
- Financial: annual income, monthly salary, number of accounts/cards/loans,
  interest rate, delayed payments, credit inquiries, credit mix, outstanding
  debt, utilization, credit-history months, EMI, investments and balance.
- Engineered: debt-to-income, EMI-to-salary, repayment ability,
  balance-to-debt, inquiries-per-loan and number of loan types.
- Behavioural: `fe_1` to `fe_20`, aggregated from observations available by the
  application date.
- Missingness: explicit `has_clickstream` plus preprocessing missing-value
  indicators where useful.

PII, identifiers, post-application payment fields, label fields and label dates
are excluded from model inputs.

## 7. Leakage-Safe Splitting and Preprocessing

Applications are sorted by origination month. The fixed split is:

- Training: January 2023 through June 2024.
- Validation: July 2024 through September 2024.
- Test and simulated production backfill: October 2024 through January 2025.

This creates 18 training months, 3 validation months and 4 test months. The
model selection threshold is chosen using validation data. Test months are not
used for fitting, feature selection, model selection or threshold selection.

The scikit-learn `ColumnTransformer` performs:

- Numeric median imputation, optional missing indicators and robust scaling.
- Categorical most-frequent imputation and one-hot encoding with unknown
  categories ignored.

All preprocessing is stored inside each candidate model pipeline. Calling
`fit()` on the training partition is the only operation that learns
preprocessing parameters.

## 8. Model Training and Selection

Two candidates provide a defensible comparison without unnecessary complexity:

- Logistic Regression with class balancing as the interpretable baseline.
- HistGradientBoostingClassifier as the nonlinear candidate.

Candidate selection uses validation PR-AUC as the primary metric because the
positive class is less frequent and credit-risk decisions depend on useful
precision-recall trade-offs. ROC-AUC, precision, recall, F1, confusion matrix
and Brier score are also reported.

The operating threshold is selected on validation data by maximizing F1,
subject to a minimum recall of 0.70 when that constraint is feasible. The
selected model and threshold are then frozen before test backfill.

Model bank artefacts include:

- `model.joblib`
- `metadata.json`
- `validation_metrics.json`
- `feature_schema.json`
- `reference_distribution.json`

The model version combines a UTC training timestamp and a short training-data
fingerprint.

## 9. Batch Inference and Backfill

Inference is monthly and idempotent. For a requested logical date, the task
selects applications in that month, loads the current champion model, validates
the feature schema, writes a month partition and safely overwrites only that
partition on rerun.

Airflow catchup and explicit backfill will demonstrate predictions across
October 2024 through January 2025. The full build DAG also runs all available
production months in one assessor-friendly execution, so grading does not
depend on manually issuing four separate backfill commands.

## 10. Monitoring

### Performance

Once the MOB6 label is available, each prediction month records:

- sample count and actual default prevalence
- predicted-positive rate
- ROC-AUC and PR-AUC
- precision, recall and F1
- Brier score

### Stability

The training partition is the reference population. Each inference month
records:

- prediction PSI
- PSI for a curated set of important numeric features
- missing-rate changes
- categorical unseen-rate where applicable

PSI interpretation:

- below 0.10: stable
- 0.10 to below 0.25: investigate
- 0.25 or above: material drift

Monitoring output includes a tidy gold table plus:

- performance metrics over time
- actual versus predicted default rate
- prediction PSI over time
- feature PSI heatmap

## 11. Governance

The proposed standard operating procedure is:

- Review monitoring monthly after outcome maturity.
- Investigate when PR-AUC falls by at least 10% relative to validation, recall
  falls below 0.65, or PSI reaches 0.10.
- Start retraining assessment when prediction PSI or important-feature PSI is
  at least 0.25, or when two consecutive months breach a performance warning.
- Retrain on an expanding window only after labels mature.
- Promote a challenger only if it passes schema checks, improves the agreed
  selection metric and does not materially weaken recall.
- Retain the previous champion and metadata for rollback.

The assignment implements batch deployment. A future online API is described
as an extension, not implemented as an unrequested production service.

## 12. Airflow Design

The main DAG contains these task groups:

```text
validate_inputs
  -> build_bronze
  -> build_silver
  -> [build_feature_store, build_label_store]
  -> train_and_select_model
  -> backfill_predictions
  -> compute_monitoring
  -> render_monitoring_charts
  -> validate_outputs
```

Tasks exchange paths and small metadata through XCom, not dataframes. Each task
can be rerun safely. Input, schema and output checks fail loudly with actionable
messages. Airflow retries transient task failures once.

## 13. Docker Design

`docker-compose build` builds a pinned Airflow image with project Python
dependencies. `docker-compose up` initializes the Airflow database, creates a
known local administrator account and starts the webserver and scheduler.

The project, data, datamart, model bank, logs and monitoring output are mounted
into the containers. The Airflow UI is exposed at `http://localhost:8080`.

The submission package includes:

```text
dags/
src/
tests/
data/
datamart/
model_bank/
monitoring/
Dockerfile
docker-compose.yaml
requirements.txt
Readme.txt
```

## 14. Testing and Acceptance Criteria

Unit tests cover:

- MOB and DPD calculations.
- the MOB6/30-DPD label rule.
- as-of joins never selecting future data.
- clickstream absence retaining the application.
- fixed temporal split boundaries.
- preprocessing fitted without validation/test rows.
- PSI calculations and metric edge cases.
- prediction output schema and partition idempotence.

Integration acceptance requires:

1. `docker-compose build` succeeds from a clean project directory.
2. `docker-compose up` exposes a usable Airflow UI.
3. The DAG imports without errors and completes successfully.
4. The run creates model artefacts, monthly predictions, monitoring tables and
   four required monitoring charts.
5. Output validation confirms 12,500 unique feature rows and label rows before
   temporal splitting.
6. Test predictions cover October 2024 through January 2025.
7. The final PDF contains no more than 10 slides and includes actual monitoring
   results generated by the pipeline.

## 15. Slideument Structure

1. Business objective and executive summary.
2. Data sources, label definition and leakage controls.
3. End-to-end architecture and Airflow flow.
4. Point-in-time feature engineering.
5. Temporal evaluation protocol.
6. Model comparison and champion selection.
7. Batch inference, model bank and gold tables.
8. Performance monitoring results.
9. Stability monitoring results.
10. Governance, retraining and deployment recommendations.

