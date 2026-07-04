from pathlib import Path

import joblib
import pandas as pd


class FraudPredictor:
    def __init__(self):
        self.models_directory = Path("models")

        self.model = joblib.load(self.models_directory / "best_model.pkl")
        self.scaler = joblib.load(self.models_directory / "scaler.pkl")
        self.feature_columns = joblib.load(
            self.models_directory / "feature_columns.pkl"
        )

    def preprocess(self, dataframe):
        dataframe = dataframe.copy()

        columns_to_scale = ["Time", "Amount"]

        dataframe[columns_to_scale] = self.scaler.transform(
            dataframe[columns_to_scale]
        )

        dataframe = dataframe[self.feature_columns]

        return dataframe

    def predict(self, dataframe):
        processed_data = self.preprocess(dataframe)

        predictions = self.model.predict(processed_data)
        probabilities = self.model.predict_proba(processed_data)[:, 1]

        results = dataframe.copy()
        results["Prediction"] = predictions
        results["Fraud Probability"] = probabilities

        results["Prediction"] = results["Prediction"].map(
            {
                0: "Legitimate",
                1: "Fraud",
            }
        )

        return results

    def predict_single(self, transaction):
        if isinstance(transaction, dict):
            dataframe = pd.DataFrame([transaction])
        else:
            dataframe = pd.DataFrame([transaction.to_dict()])

        result = self.predict(dataframe)

        prediction = result.iloc[0]["Prediction"]
        probability = result.iloc[0]["Fraud Probability"]

        return prediction, probability

    def predict_batch(self, csv_file):
        dataframe = pd.read_csv(csv_file)
        predictions = self.predict(dataframe)
        return predictions


if __name__ == "__main__":
    predictor = FraudPredictor()

    sample_transaction = {
        "Time": 10000,
        "V1": -1.359807,
        "V2": -0.072781,
        "V3": 2.536347,
        "V4": 1.378155,
        "V5": -0.338321,
        "V6": 0.462388,
        "V7": 0.239599,
        "V8": 0.098698,
        "V9": 0.363787,
        "V10": 0.090794,
        "V11": -0.551600,
        "V12": -0.617801,
        "V13": -0.991390,
        "V14": -0.311169,
        "V15": 1.468177,
        "V16": -0.470401,
        "V17": 0.207971,
        "V18": 0.025791,
        "V19": 0.403993,
        "V20": 0.251412,
        "V21": -0.018307,
        "V22": 0.277838,
        "V23": -0.110474,
        "V24": 0.066928,
        "V25": 0.128539,
        "V26": -0.189115,
        "V27": 0.133558,
        "V28": -0.021053,
        "Amount": 149.62,
    }

    prediction, probability = predictor.predict_single(sample_transaction)

    print(f"Prediction: {prediction}")
    print(f"Fraud Probability: {probability:.4f}")