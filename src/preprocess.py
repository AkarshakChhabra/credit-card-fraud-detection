from pathlib import Path

import joblib
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


class DataPreprocessor:
    def __init__(
        self,
        data_path="data/creditcard.csv",
        models_directory="models",
        test_size=0.2,
        random_state=42,
    ):
        self.data_path = Path(data_path)
        self.models_directory = Path(models_directory)
        self.test_size = test_size
        self.random_state = random_state
        self.models_directory.mkdir(parents=True, exist_ok=True)

    def load_data(self):
        dataframe = pd.read_csv(self.data_path)
        return dataframe

    def split_features_and_target(self, dataframe):
        features = dataframe.drop(columns="Class")
        target = dataframe["Class"]
        return features, target

    def split_data(self, features, target):
        return train_test_split(
            features,
            target,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=target,
        )

    def scale_data(self, x_train, x_test):
        scaler = StandardScaler()

        columns_to_scale = ["Time", "Amount"]

        x_train = x_train.copy()
        x_test = x_test.copy()

        x_train[columns_to_scale] = scaler.fit_transform(
            x_train[columns_to_scale]
        )

        x_test[columns_to_scale] = scaler.transform(
            x_test[columns_to_scale]
        )

        joblib.dump(scaler, self.models_directory / "scaler.pkl")
        joblib.dump(
            x_train.columns.tolist(),
            self.models_directory / "feature_columns.pkl",
        )

        return x_train, x_test

    def balance_data(self, x_train, y_train):
        smote = SMOTE(random_state=self.random_state)
        x_balanced, y_balanced = smote.fit_resample(x_train, y_train)
        return x_balanced, y_balanced

    def prepare_data(self):
        dataframe = self.load_data()

        features, target = self.split_features_and_target(dataframe)

        x_train, x_test, y_train, y_test = self.split_data(
            features,
            target,
        )

        x_train, x_test = self.scale_data(
            x_train,
            x_test,
        )

        x_train, y_train = self.balance_data(
            x_train,
            y_train,
        )

        return (
            dataframe,
            x_train,
            x_test,
            y_train,
            y_test,
        )


if __name__ == "__main__":
    preprocessor = DataPreprocessor()
    _, x_train, x_test, y_train, y_test = preprocessor.prepare_data()

    print(f"Training samples: {len(x_train)}")
    print(f"Testing samples: {len(x_test)}")
    print(f"Fraud cases in test set: {y_test.sum()}")