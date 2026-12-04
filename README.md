# AI-Based Employee Attrition Prediction System

## Project Overview

The AI-Based Employee Attrition Prediction System is a Machine Learning project that analyzes employee data and predicts whether an employee is likely to leave an organization.

The project helps HR teams understand employee attrition patterns through an interactive analytics dashboard and a machine learning prediction system.

## Problem Statement

Employee attrition is a major challenge for organizations. Losing employees can increase recruitment costs and affect business productivity.

This project uses Machine Learning to identify employee attrition patterns and estimate the likelihood of employees leaving the organization.

## Project Objectives

- Analyze employee data using Exploratory Data Analysis (EDA).
- Identify patterns related to employee attrition.
- Train and evaluate Machine Learning classification models.
- Predict employee attrition using employee information.
- Display HR analytics through an interactive dashboard.

## Dataset

**Dataset:** IBM HR Analytics Employee Attrition Dataset

**Source:** [Kaggle – IBM HR Analytics](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)

- Total Records: 1,470 employees
- Target Variable: Attrition
- Target Classes: Yes / No

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Plotly
- Joblib

## Machine Learning Workflow

1. Data Collection
2. Data Cleaning
3. Exploratory Data Analysis (EDA)
4. Feature and Target Selection
5. Train-Test Split
6. Data Preprocessing
7. Model Training
8. Model Evaluation
9. Best Model Selection
10. Model Saving

## Machine Learning Models

The following classification models were implemented:

- Logistic Regression
- Decision Tree Classifier

**Best Model Selected:** Logistic Regression (based on F1-score comparison).

## Model Evaluation

The models were evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC Score

**Reported ROC-AUC:** Approximately 0.653 for the displayed evaluation result.

## Dashboard Features

- Total Employees
- Active Employees
- Total Attrition
- Attrition Rate
- Average Employee Age
- Attrition by Department
- Attrition by Gender
- Employee Age Distribution
- Job Satisfaction Analysis
- Attrition by Education Field
- Department, Gender, and Job Role filters
- Downloadable employee data

## Employee Attrition Prediction

The application allows users to enter employee details and receive:

- Predicted employee attrition status
- Estimated attrition probability
- Visual probability progress bar

## Project Structure

```text
AI-Based Employee Attrition Prediction System/
│
├── data/
│   └── employee_attrition.csv
│
├── train_model.py
├── app.py
├── best_attrition_model.pkl
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the project folder

```bash
cd AI-Based Employee Attrition Prediction System
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the Streamlit application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in your terminal.

## Future Improvements

- Improve model performance through hyperparameter tuning.
- Add more advanced Machine Learning models.
- Improve employee attrition risk analysis.
- Deploy the application online.
- Add more interactive HR analytics features.

## Author

Developed as a Machine Learning project to apply practical skills in Python, Data Analysis, Machine Learning, and Streamlit.
