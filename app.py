from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from src.predict import FraudPredictor
from src.utils import (
    amount_distribution_chart,
    class_distribution_chart,
    correlation_heatmap,
    dataset_summary,
    download_predictions,
    feature_importance_chart,
    fraud_amount_chart,
    load_dataset,
    load_feature_columns,
    load_model,
    load_model_metrics,
    model_comparison_chart,
    prediction_pie_chart,
)


st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
)

css_path = Path("assets/style.css")

if css_path.exists():
    with open(css_path) as stylesheet:
        st.markdown(
            f"<style>{stylesheet.read()}</style>",
            unsafe_allow_html=True,
        )

st.title("💳 Credit Card Fraud Detection Dashboard")

pages = [
    "Home",
    "Dataset Overview",
    "EDA Visualizations",
    "Model Performance",
    "Single Transaction Prediction",
    "Batch Prediction",
    "About",
]

selected_page = st.sidebar.radio(
    "Navigation",
    pages,
)

try:
    dataset = load_dataset()
except Exception:
    dataset = None

try:
    metrics = load_model_metrics()
except Exception:
    metrics = None

try:
    predictor = FraudPredictor()
except Exception:
    predictor = None


if selected_page == "Home":
    st.header("Machine Learning Based Fraud Detection")

    st.write(
        """
        This project predicts whether a credit card transaction is
        fraudulent using supervised machine learning.

        The application includes:

        - Exploratory Data Analysis
        - Multiple ML models
        - Automatic best model selection
        - Interactive visualizations
        - Single transaction prediction
        - Batch prediction using CSV files
        """
    )

    if dataset is not None:
        summary = dataset_summary(dataset)

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Transactions",
                f"{summary['Rows']:,}",
            )

            st.metric(
                "Features",
                summary["Columns"] - 1,
            )

        with col2:
            st.metric(
                "Fraud Cases",
                summary["Fraud Transactions"],
            )

            st.metric(
                "Legitimate",
                summary["Legitimate Transactions"],
            )

        with col3:
            st.metric(
                "Fraud Rate",
                f"{summary['Fraud Percentage']}%",
            )

    else:
        st.warning(
            "Dataset not found. Place creditcard.csv inside the data folder."
        )


elif selected_page == "Dataset Overview":
    st.header("Dataset Overview")

    if dataset is None:
        st.error("Dataset not available.")
        st.stop()

    st.subheader("Dataset Shape")

    rows, columns = dataset.shape

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Rows", rows)

    with col2:
        st.metric("Columns", columns)

    st.subheader("First Five Rows")

    st.dataframe(
        dataset.head(),
        use_container_width=True,
    )

    st.subheader("Statistical Summary")

    st.dataframe(
        dataset.describe(),
        use_container_width=True,
    )

    st.subheader("Missing Values")

    missing = dataset.isnull().sum().reset_index()
    missing.columns = ["Column", "Missing Values"]

    st.dataframe(
        missing,
        use_container_width=True,
    )

    st.subheader("Transaction Distribution")

    st.plotly_chart(
        class_distribution_chart(dataset),
        use_container_width=True,
    )

    st.subheader("Sample Fraud Transactions")

    st.dataframe(
        dataset[dataset["Class"] == 1].head(10),
        use_container_width=True,
    )
elif selected_page == "EDA Visualizations":
    st.header("Exploratory Data Analysis")

    if dataset is None:
        st.error("Dataset not available.")
        st.stop()

    st.subheader("Transaction Class Distribution")
    st.plotly_chart(
        class_distribution_chart(dataset),
        use_container_width=True,
    )

    st.subheader("Transaction Amount Distribution")
    st.plotly_chart(
        amount_distribution_chart(dataset),
        use_container_width=True,
    )

    st.subheader("Amount Distribution by Class")
    st.plotly_chart(
        fraud_amount_chart(dataset),
        use_container_width=True,
    )

    st.subheader("Correlation Heatmap")

    with st.spinner("Generating correlation heatmap..."):
        st.plotly_chart(
            correlation_heatmap(dataset),
            use_container_width=True,
        )


elif selected_page == "Model Performance":
    st.header("Model Performance")

    if metrics is None:
        st.warning(
            "Model metrics not found. Train the model first."
        )
        st.stop()

    st.dataframe(
        metrics,
        use_container_width=True,
    )

    st.subheader("ROC-AUC Comparison")

    st.plotly_chart(
        model_comparison_chart(metrics),
        use_container_width=True,
    )

    model = load_model()
    feature_columns = load_feature_columns()

    feature_chart = feature_importance_chart(
        model,
        feature_columns,
    )

    if feature_chart is not None:
        st.subheader("Feature Importance")

        st.plotly_chart(
            feature_chart,
            use_container_width=True,
        )
    else:
        st.info(
            "Feature importance is available only for tree-based models."
        )


elif selected_page == "Single Transaction Prediction":
    st.header("Single Transaction Prediction")

    if predictor is None:
        st.warning(
            "Model not found. Train the model first."
        )
        st.stop()

    st.write(
        "Enter the transaction details below."
    )

    feature_columns = load_feature_columns()

    transaction = {}

    columns = st.columns(2)

    for index, feature in enumerate(feature_columns):
        column = columns[index % 2]

        default_value = 0.0

        if feature == "Amount":
            default_value = 100.0

        if feature == "Time":
            default_value = 0.0

        with column:
            transaction[feature] = st.number_input(
                feature,
                value=float(default_value),
                format="%.6f",
            )

    if st.button(
        "Predict Transaction",
        use_container_width=True,
    ):
        input_dataframe = pd.DataFrame([transaction])

        prediction, probability = predictor.predict_single(
            input_dataframe.iloc[0]
        )

        if prediction == "Fraud":
            st.error("Fraudulent Transaction Detected")
        else:
            st.success("Legitimate Transaction")

        st.metric(
            "Fraud Probability",
            f"{probability:.2%}",
        )

        probability_chart = px.bar(
            x=["Fraud Probability"],
            y=[probability],
            text=[f"{probability:.2%}"],
        )

        probability_chart.update_layout(
            yaxis_title="Probability",
            xaxis_title="",
            showlegend=False,
        )

        st.plotly_chart(
            probability_chart,
            use_container_width=True,
        )
elif selected_page == "Batch Prediction":
    st.header("Batch Prediction")

    if predictor is None:
        st.warning("Model not found. Train the model first.")
        st.stop()

    uploaded_file = st.file_uploader(
        "Upload a CSV file",
        type=["csv"],
    )

    if uploaded_file is not None:
        try:
            predictions = predictor.predict_batch(uploaded_file)

            st.success("Prediction completed successfully.")

            st.subheader("Prediction Results")

            st.dataframe(
                predictions.head(20),
                use_container_width=True,
            )

            st.subheader("Prediction Distribution")

            st.plotly_chart(
                prediction_pie_chart(predictions),
                use_container_width=True,
            )

            csv_data = predictions.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download Predictions",
                data=csv_data,
                file_name="predictions.csv",
                mime="text/csv",
                use_container_width=True,
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


elif selected_page == "About":
    st.header("About")

    st.markdown(
        """
### Credit Card Fraud Detection

This project demonstrates a complete machine learning workflow for
detecting fraudulent credit card transactions.

### Workflow

- Data preprocessing
- Handling class imbalance with SMOTE
- Exploratory Data Analysis
- Model training
- Model comparison
- Best model selection
- Model deployment with Streamlit

### Machine Learning Models

- Logistic Regression
- Decision Tree
- Random Forest

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

### Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Streamlit
- Joblib
- Imbalanced-learn
"""
    )

    st.divider()

    st.write(
        "Built as an end-to-end machine learning portfolio project."
    )