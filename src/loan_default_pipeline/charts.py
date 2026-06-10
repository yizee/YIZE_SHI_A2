from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.ticker import PercentFormatter


NAVY = "#17324D"
BLUE = "#2F6B9A"
TEAL = "#2A9D8F"
ORANGE = "#F4A261"
RED = "#D1495B"
GREY = "#66788A"
GRID = "#DDE5EC"


def _set_style() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.titleweight": "bold",
            "axes.titlesize": 15,
            "axes.labelsize": 11,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
        }
    )


def _prepare_monthly(monthly: pd.DataFrame) -> pd.DataFrame:
    result = monthly.copy()
    result["prediction_month"] = pd.to_datetime(
        result["prediction_month"], errors="raise"
    )
    return result.sort_values("prediction_month")


def _format_month_axis(axis: plt.Axes) -> None:
    axis.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    axis.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    axis.set_xlabel("")
    axis.spines[["top", "right"]].set_visible(False)


def _save(figure: plt.Figure, path: Path) -> Path:
    figure.tight_layout()
    figure.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(figure)
    return path


def render_performance_chart(
    monthly: pd.DataFrame, output_path: Path
) -> Path:
    data = _prepare_monthly(monthly)
    figure, axis = plt.subplots(figsize=(12.8, 7.2))
    series = [
        ("roc_auc", "ROC-AUC", NAVY),
        ("pr_auc", "PR-AUC", BLUE),
        ("recall", "Recall", TEAL),
        ("precision", "Precision", ORANGE),
        ("f1", "F1", RED),
    ]
    for column, label, color in series:
        axis.plot(
            data["prediction_month"],
            data[column],
            marker="o",
            linewidth=2.4,
            markersize=6,
            label=label,
            color=color,
        )
    axis.set_title("Model Performance by Application Month", loc="left")
    axis.set_ylabel("Metric value")
    axis.set_ylim(0, 1)
    axis.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    _format_month_axis(axis)
    return _save(figure, output_path)


def render_rate_chart(monthly: pd.DataFrame, output_path: Path) -> Path:
    data = _prepare_monthly(monthly)
    figure, axis = plt.subplots(figsize=(12.8, 7.2))
    series = [
        ("actual_default_rate", "Actual default rate", NAVY),
        (
            "predicted_positive_rate",
            "Predicted-positive rate",
            ORANGE,
        ),
        (
            "average_default_probability",
            "Average predicted probability",
            TEAL,
        ),
    ]
    for column, label, color in series:
        axis.plot(
            data["prediction_month"],
            data[column],
            marker="o",
            linewidth=2.6,
            markersize=7,
            label=label,
            color=color,
        )
    axis.set_title(
        "Observed Default Rate vs Model Risk Signals", loc="left"
    )
    axis.set_ylabel("Share of applications")
    axis.yaxis.set_major_formatter(PercentFormatter(1.0))
    axis.set_ylim(bottom=0)
    axis.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    _format_month_axis(axis)
    return _save(figure, output_path)


def render_prediction_psi_chart(
    monthly: pd.DataFrame, output_path: Path
) -> Path:
    data = _prepare_monthly(monthly)
    figure, axis = plt.subplots(figsize=(12.8, 7.2))
    colors = [
        RED if value >= 0.25 else ORANGE if value >= 0.10 else TEAL
        for value in data["prediction_psi"]
    ]
    axis.bar(
        data["prediction_month"],
        data["prediction_psi"],
        width=18,
        color=colors,
    )
    axis.axhline(
        0.10, color=ORANGE, linestyle="--", linewidth=1.8, label="Investigate"
    )
    axis.axhline(
        0.25, color=RED, linestyle="--", linewidth=1.8, label="Material drift"
    )
    axis.set_title("Prediction Distribution Stability", loc="left")
    axis.set_ylabel("Population Stability Index (PSI)")
    axis.set_ylim(bottom=0)
    axis.legend(loc="upper left")
    _format_month_axis(axis)
    return _save(figure, output_path)


def render_feature_psi_heatmap(
    feature_stability: pd.DataFrame, output_path: Path
) -> Path:
    data = feature_stability.copy()
    data["prediction_month"] = pd.to_datetime(
        data["prediction_month"], errors="raise"
    ).dt.strftime("%b %Y")
    matrix = data.pivot(
        index="feature",
        columns="prediction_month",
        values="feature_psi",
    )
    ordered_months = (
        feature_stability.assign(
            month=pd.to_datetime(feature_stability["prediction_month"])
        )
        .sort_values("month")["month"]
        .dt.strftime("%b %Y")
        .drop_duplicates()
        .tolist()
    )
    matrix = matrix.reindex(columns=ordered_months)
    matrix.index = [
        str(feature).replace("_", " ").title() for feature in matrix.index
    ]
    figure_height = max(5.5, 0.52 * len(matrix) + 2.0)
    figure, axis = plt.subplots(figsize=(12.8, figure_height))
    sns.heatmap(
        matrix,
        annot=True,
        fmt=".2f",
        cmap=sns.color_palette(
            ["#E8F3F1", "#F9E3B4", "#E9A3AA"], as_cmap=True
        ),
        vmin=0,
        vmax=0.30,
        linewidths=0.8,
        linecolor="white",
        cbar_kws={"label": "PSI"},
        ax=axis,
    )
    axis.set_title("Feature Stability Heatmap", loc="left")
    axis.set_xlabel("")
    axis.set_ylabel("")
    return _save(figure, output_path)


def render_monitoring_charts(
    monthly: pd.DataFrame,
    feature_stability: pd.DataFrame,
    output_dir: Path,
) -> list[Path]:
    if monthly.empty or feature_stability.empty:
        raise ValueError("Monitoring charts require non-empty monitoring tables")
    output_dir.mkdir(parents=True, exist_ok=True)
    _set_style()
    return [
        render_performance_chart(
            monthly, output_dir / "performance_over_time.png"
        ),
        render_rate_chart(
            monthly, output_dir / "default_rate_comparison.png"
        ),
        render_prediction_psi_chart(
            monthly, output_dir / "prediction_psi_over_time.png"
        ),
        render_feature_psi_heatmap(
            feature_stability, output_dir / "feature_psi_heatmap.png"
        ),
    ]
