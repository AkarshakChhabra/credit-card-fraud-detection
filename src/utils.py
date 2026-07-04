from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px


DATA_PATH = Path("data/creditcard.csv")
MODELS_DIRECTORY = Path("models")


def load_dataset():
    return pd.read_csv(DATA_PATH)


def load_model():
    return joblib.load(MODELS_DIRECTORY / "best_model.pkl")


def load_scaler():
    return joblib.load(MODELS_DIRECTORY / "scaler.pkl")


def load_feature_columns():
    return joblib.load(MODELS_DIRECTORY / "feature_columns.pkl")


def load_model_metrics():
    return pd.read_csv(MODELS_DIRECTORY / "model_metrics.csv")


def dataset_summary(dataframe):
    fraud_count = int(dataframe["Class"].sum())
    genuine_count = len(dataframe) - fraud_count

    return {
        "Rows": len(dataframe),
        "Columns": dataframe.shape[1],
        "Fraud Transactions": fraud_count,
        "Legitimate Transactions": genuine_count,
        "Fraud Percentage": round(
            fraud_count / len(dataframe) * 100,
            4,
        ),
    }


def class_distribution_chart(dataframe):
    counts = (
        dataframe["Class"]
        .value_counts()
        .rename(index={0: "Legitimate", 1: "Fraud"})
        .reset_index()
    )

    counts.columns = ["Class", "Count"]

    figure = px.bar(
        counts,
        x="Class",
        y="Count",
        color="Class",
        title="Transaction Distribution",
        text="Count",
    )

    figure.update_layout(showlegend=False)

    return figure


def amount_distribution_chart(dataframe):
    figure = px.histogram(
        dataframe,
        x="Amount",
        nbins=60,
        title="Transaction Amount Distribution",
    )

    return figure


def fraud_amount_chart(dataframe):
    figure = px.box(
        dataframe,
        x="Class",
        y="Amount",
        color="Class",
        labels={
            "Class": "Transaction Type",
        },
    )

    figure.update_xaxes(
        tickvals=[0, 1],
        ticktext=["Legitimate", "Fraud"],
    )

    return figure


def correlation_heatmap(dataframe):
    correlation = dataframe.corr(numeric_only=True)

    figure = px.imshow(
        correlation,
        color_continuous_scale="RdBu_r",
        title="Feature Correlation Heatmap",
        aspect="auto",
    )

    return figure


def model_comparison_chart(metrics):
    figure = px.bar(
        metrics,
        x="Model",
        y="ROC-AUC",
        color="Model",
        text="ROC-AUC",
        title="Model Comparison",
    )

    figure.update_layout(showlegend=False)

    return figure


def prediction_pie_chart(predictions):
    counts = (
        predictions["Prediction"]
        .value_counts()
        .reset_index()
    )

    counts.columns = ["Prediction", "Count"]

    figure = px.pie(
        counts,
        names="Prediction",
        values="Count",
        title="Prediction Distribution",
    )

    return figure


def feature_importance_chart(model, feature_names):
    if not hasattr(model, "feature_importances_"):
        return None

    importance = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": model.feature_importances_,
        }
    )

    importance = (
        importance
        .sort_values("Importance", ascending=False)
        .head(15)
    )

    figure = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top Feature Importances",
    )

    figure.update_layout(yaxis={"categoryorder": "total ascending"})

    return figure


def download_predictions(dataframe, file_path):
    dataframe.to_csv(file_path, index=False)
    return file_path