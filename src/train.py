from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from sklearn.tree import DecisionTreeClassifier

from src.preprocess import DataPreprocessor


class ModelTrainer:
    def __init__(self):
        self.models_directory = Path("models")
        self.models_directory.mkdir(parents=True, exist_ok=True)

        self.models = {
            "Logistic Regression": LogisticRegression(
                max_iter=1000,
                random_state=42,
            ),
            "Decision Tree": DecisionTreeClassifier(
                random_state=42,
            ),
            "Random Forest": RandomForestClassifier(
                n_estimators=200,
                random_state=42,
                n_jobs=-1,
            ),
        }

    def evaluate_model(self, model, x_test, y_test):
        predictions = model.predict(x_test)
        probabilities = model.predict_proba(x_test)[:, 1]

        return {
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1 Score": f1_score(y_test, predictions, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, probabilities),
        }

    def train(self):
        (
            _,
            x_train,
            x_test,
            y_train,
            y_test,
        ) = DataPreprocessor().prepare_data()

        metrics = []
        trained_models = {}

        for model_name, model in self.models.items():
            model.fit(x_train, y_train)

            scores = self.evaluate_model(
                model,
                x_test,
                y_test,
            )

            scores["Model"] = model_name

            metrics.append(scores)
            trained_models[model_name] = model

        metrics_dataframe = pd.DataFrame(metrics)

        metrics_dataframe = metrics_dataframe[
            [
                "Model",
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "ROC-AUC",
            ]
        ]

        metrics_dataframe = metrics_dataframe.sort_values(
            by="ROC-AUC",
            ascending=False,
        ).reset_index(drop=True)

        best_model_name = metrics_dataframe.iloc[0]["Model"]
        best_model = trained_models[best_model_name]

        joblib.dump(
            best_model,
            self.models_directory / "best_model.pkl",
        )

        metrics_dataframe.to_csv(
            self.models_directory / "model_metrics.csv",
            index=False,
        )

        print("\nModel Performance\n")
        print(metrics_dataframe)

        print(f"\nBest Model: {best_model_name}")
        print("Model saved successfully.")


if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.train()