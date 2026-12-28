# ✈️ Airline Passenger Satisfaction Prediction Using Machine Learning

## 📌 Project Overview

Airline passenger satisfaction plays an important role in improving airline service quality and customer experience.

This project aims to develop a Machine Learning classification model that predicts whether an airline passenger is **Satisfied** or **Neutral or Dissatisfied** based on passenger details, travel information, flight details and airline service ratings.

The project follows an end-to-end Machine Learning workflow, starting from data collection and Exploratory Data Analysis (EDA) to model development, evaluation, hyperparameter tuning and deployment using Streamlit.

## 🎯 Business Problem

Airlines need to understand passenger experiences and identify factors that influence customer satisfaction.

By analysing passenger information, flight details and service ratings, Machine Learning can help identify satisfaction patterns and support data-driven service improvements.

## 🎯 Project Objectives

- Analyse airline passenger satisfaction data.
- Perform Exploratory Data Analysis to identify patterns and relationships.
- Handle missing values and investigate outliers.
- Perform feature engineering and preprocessing.
- Build and compare multiple classification algorithms.
- Optimize model hyperparameters using GridSearchCV.
- Evaluate model performance using classification metrics.
- Deploy the trained model using Streamlit.

## 📂 Dataset Information

- **Dataset:** Airline Passenger Satisfaction
- **Total Records:** 129,880
- **Original Features:** 23 input columns and 1 target column
- **Target Variable:** Satisfaction
- **Problem Type:** Supervised Machine Learning – Binary Classification

### Target Classes

1. Satisfied
2. Neutral or Dissatisfied

### Dataset Features

The dataset includes:

- Passenger information: Gender, Age and Customer Type.
- Travel information: Type of Travel and Class.
- Flight information: Flight Distance, Departure Delay and Arrival Delay.
- Service ratings: Online Boarding, Seat Comfort, On-board Service, Cleanliness, Food and Drink, In-flight Wifi and other service ratings.

## 🛠️ Technologies and Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- XGBoost
- Joblib
- Streamlit

## 🔍 Project Workflow

### 1. Data Collection

- Loaded the dataset using Pandas.
- Examined dataset dimensions, column names and data types.
- Inspected numerical and categorical features.

### 2. Exploratory Data Analysis (EDA)

Performed:

- Data type analysis.
- Missing value analysis.
- Duplicate analysis.
- Univariate analysis.
- Bivariate analysis.
- Multivariate analysis.
- Target variable analysis.
- Correlation analysis.
- Outlier detection.
- Business insight exploration.

### 3. Data Cleaning and Feature Engineering

- Identified missing values in Arrival Delay.
- Investigated duplicate records.
- Removed the irrelevant ID column.
- Created a new feature called Comfort Rating.

**Comfort Rating** was calculated using the average of:

- Seat Comfort
- On-board Service
- Leg Room Service

### 4. Data Preprocessing

- Separated independent variables (X) and dependent variable (y).
- Encoded the target variable.
- Performed an 80:20 train-test split using stratified sampling.
- Applied median imputation for numerical features.
- Applied most frequent imputation for categorical features.
- Used StandardScaler for numerical feature scaling.
- Applied OneHotEncoder for categorical feature encoding.

Preprocessing was incorporated into the model pipeline to avoid data leakage during cross-validation.

### 5. Model Building

The following classification algorithms were compared:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Decision Tree
- Random Forest
- XGBoost

Different sampling and class-weight strategies were also investigated.

### 6. Model Evaluation

Models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC Score

### 7. Hyperparameter Tuning

GridSearchCV was used to search for suitable hyperparameters through cross-validation.

The notebook includes an XGBoost tuning experiment. The initial model comparison also identified Random Forest as the highest-scoring candidate, so the final model-selection process is being reviewed.

### 8. Model Saving and Deployment

- Saved the trained model using Joblib.
- Loaded the saved model for prediction.
- Developed an interactive Streamlit application.
- Accepted passenger details and service ratings as input.
- Displayed the predicted satisfaction class and probability.

## 📊 Model Performance

The following are the recorded test results from the XGBoost experiment in the notebook:

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 94.71% |
| Precision (Satisfied) | 90.82% |
| Recall (Satisfied) | 97.70% |
| F1-score (Satisfied) | 94.13% |
| ROC-AUC | 0.9950 |

**Note:** These are the recorded XGBoost experiment results, not yet a confirmed final best-model comparison. The Random Forest and XGBoost experiments should be reconciled before claiming the final selected model.

## 🌐 Streamlit Application

The project includes an interactive Streamlit application with:

- Project dashboard.
- Passenger satisfaction distribution.
- Passenger information input.
- Travel and flight information input.
- Airline service rating inputs.
- Satisfaction prediction.
- Prediction probability display.
- About Project section.

## 📁 Project Structure

```text
airline-passenger-satisfaction-prediction/
│
├── app.py
├── Airline Passenger Satisfaction Prediction.ipynb
├── airline_passenger_satisfaction_model.pkl
├── airline_passenger_satisfaction.csv
├── requirements.txt
└── README.md
```

## ⚙️ Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/airline-passenger-satisfaction-prediction.git
```

### Step 2: Navigate to the project directory

```bash
cd airline-passenger-satisfaction-prediction
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📌 Key Learning Outcomes

Through this project, I gained practical experience in:

- Exploratory Data Analysis.
- Data cleaning and missing value treatment.
- Feature engineering.
- Handling categorical and numerical features.
- Building classification models.
- Cross-validation and model comparison.
- Hyperparameter tuning using GridSearchCV.
- Model evaluation and threshold selection.
- Saving and loading ML models using Joblib.
- Deploying Machine Learning applications using Streamlit.

## 🚀 Future Improvements

- Improve model selection through systematic cross-validation.
- Perform additional feature importance analysis.
- Explore advanced classification algorithms.
- Improve the Streamlit dashboard with additional visualizations.
- Deploy the application on a cloud platform.


---

*This project was developed as part of my practical learning journey in Machine Learning and Data Science.*
