# Feature Engineering & Preprocessing Pipeline

## Project Overview

This project implements a robust, reusable, and leak-free Machine Learning preprocessing pipeline using Python and Scikit-Learn.

The pipeline handles missing values, numerical feature scaling, categorical feature encoding, correlation analysis, and feature importance analysis using the UCI Bank Marketing Dataset.

## Dataset

- **Dataset:** UCI Bank Marketing Dataset
- **Records:** 45,211
- **Original Columns:** 17
- **Target Variable:** `y`
- **Problem Type:** Binary Classification

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- Jupyter Notebook
- Joblib

## Key Implementations

1. Data loading and exploratory data analysis.
2. Train-test splitting before preprocessing.
3. Numerical missing value imputation using median.
4. Categorical missing value imputation using most frequent values.
5. Numerical feature scaling using StandardScaler.
6. Categorical feature encoding using OneHotEncoder.
7. ColumnTransformer for combining preprocessing operations.
8. Correlation analysis using Pearson correlation.
9. Feature importance analysis using Mutual Information.
10. Random Forest classification.
11. Model evaluation using classification metrics.
12. Saving and reloading the complete ML pipeline using Joblib.

## Data Leakage Prevention

The dataset is split into training and testing sets before fitting preprocessing transformations.

- Preprocessing transformations are fitted only on training data.
- Test data is transformed using the already fitted preprocessing pipeline.
- The `duration` feature is excluded because it is only available after the marketing call and could introduce target leakage in a pre-call prediction scenario.
- The complete preprocessing and classification workflow is implemented using Scikit-Learn Pipeline.

## Project Structure

```text
feature-engineering-preprocessing/
│
├── data/
│   └── bank-full.csv
│
├── notebooks/
│   └── preprocessing_pipeline.ipynb
│
├── reports/
│   ├── correlation_analysis.csv
│   └── feature_importance.csv
│
├── models/
│   └── bank_marketing_pipeline.pkl
│
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/umar-kathapu/feature-engineering-preprocessing.git
```

### 2. Navigate to the Project Directory

```bash
cd feature-engineering-preprocessing
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch Jupyter Notebook

```bash
jupyter notebook
```

Open `notebooks/preprocessing_pipeline.ipynb` to explore and execute the project.

## Model Reusability

The complete preprocessing and classification pipeline is saved using Joblib.

```python
import joblib

model = joblib.load("models/bank_marketing_pipeline.pkl")

predictions = model.predict(new_data)
```

Here, `new_data` must contain the same input features used during training.

## Feature Importance

Mutual Information is used to identify the relationship between individual features and the target variable.

The analysis identifies the most informative features for predicting the target variable.

The results are saved in:

`reports/feature_importance.csv`

## Evaluation Metrics

The Random Forest classifier is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

## Expected Outcome

A reusable and leak-free Scikit-Learn preprocessing and classification pipeline that handles numerical and categorical data, performs feature analysis, and supports consistent predictions on new data.

## Author

**Umar Kathapu M**