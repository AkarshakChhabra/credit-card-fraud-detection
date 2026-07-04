# Credit Card Fraud Detection

A complete end-to-end Machine Learning project that detects fraudulent credit card transactions using classification algorithms. The project includes data preprocessing, exploratory data analysis, model training, evaluation, model selection, and deployment through an interactive Streamlit application.

## Features

* Data preprocessing and cleaning
* Exploratory Data Analysis (EDA)
* Class imbalance handling using SMOTE or class weights
* Multiple machine learning models

  * Logistic Regression
  * Decision Tree
  * Random Forest
* Automatic best model selection
* Model performance comparison
* Model persistence using Joblib
* Interactive Streamlit dashboard
* Single transaction prediction
* Batch prediction using CSV upload
* Download prediction results

## Project Structure

```text
credit-card-fraud-detection/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── creditcard.csv
│   ├── processed/
│   └── predictions/
│
├── models/
│   ├── best_model.pkl
│   ├── scaler.pkl
│   ├── feature_columns.pkl
│   └── model_metrics.csv
│
├── notebooks/
│   ├── eda.ipynb
│   └── model_training.ipynb
│
├── src/
│   ├── __init__.py
│   ├── preprocess.py
│   ├── train.py
│   ├── predict.py
│   └── utils.py
│
└── assets/
    └── style.css
```

## Dataset

Download the Credit Card Fraud Detection dataset from Kaggle and place the file inside the `data` folder.

Expected location:

```text
data/
└── creditcard.csv
```

## Installation

```bash
git clone <repository-url>
cd credit-card-fraud-detection

python -m venv venv

# Windows
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

## Train the Model

```bash
python src/train.py
```

The training script will:

* Load and preprocess the dataset
* Handle class imbalance
* Train three machine learning models
* Compare evaluation metrics
* Select the best model
* Save the trained model and preprocessing artifacts

## Run the Streamlit App

```bash
streamlit run app.py
```

## Streamlit Pages

* Home
* Dataset Overview
* EDA Visualizations
* Model Performance
* Single Transaction Prediction
* Batch Prediction
* About

## Evaluation Metrics

The models are compared using:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC Score

The model with the highest ROC-AUC score is automatically selected and saved.

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Plotly
* Streamlit
* Joblib

## Future Improvements

* Hyperparameter tuning
* Cross-validation
* Explainable AI with SHAP
* Model monitoring
* Docker deployment
* Cloud deployment using Streamlit Community Cloud

