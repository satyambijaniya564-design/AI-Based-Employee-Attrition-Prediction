import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
dataset = pd.read_csv(r"C:\Users\satya\OneDrive\Desktop\AI-Based Employee Attrition Prediction System\data\employee_attrition.csv")

# Display first 5 rows
print(dataset.head())

# Check dataset shape
print(dataset.shape)

# Check dataset information
print(dataset.info())

# Check target variable
print(dataset["Attrition"].value_counts())

# ==========================================
# PART 2: DATA CLEANING
# ==========================================

# Check missing values
print("Missing Values:")
print(dataset.isnull().sum())

# Check duplicate records
print("Duplicate Records:", dataset.duplicated().sum())

# Remove duplicate records
dataset = dataset.drop_duplicates()

# Remove unnecessary columns
columns_to_drop = [
    "EmployeeCount",
    "EmployeeNumber",
    "Over18",
    "StandardHours"
]

dataset = dataset.drop(
    columns=columns_to_drop,
    errors="ignore"
)

print("Cleaned Dataset Shape:", dataset.shape)

# ==========================================
# PART 3: EXPLORATORY DATA ANALYSIS
# ==========================================

# Attrition count
sns.countplot(data=dataset, x="Attrition")
plt.title("Employee Attrition Count")
plt.show()

# Attrition by overtime
sns.countplot(
    data=dataset,
    x="OverTime",
    hue="Attrition"
)
plt.title("Attrition Based on Overtime")
plt.show()

# Attrition by job satisfaction
sns.countplot(
    data=dataset,
    x="JobSatisfaction",
    hue="Attrition"
)
plt.title("Attrition Based on Job Satisfaction")
plt.show()

# Monthly income distribution
sns.boxplot(
    data=dataset,
    x="Attrition",
    y="MonthlyIncome"
)
plt.title("Monthly Income vs Attrition")
plt.show()

# ==========================================
# PART 4: FEATURE AND TARGET SELECTION
# ==========================================

X = dataset.drop("Attrition", axis=1)

y = dataset["Attrition"]

print("Features:")
print(X.head())

print("Target:")
print(y.head())

# ==========================================
# PART 5: TRAIN TEST SPLIT
# ==========================================

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)

# ==========================================
# PART 6: MODEL TRAINING
# ==========================================

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

# Identify numerical and categorical columns
numeric_columns = X.select_dtypes(
    include=["number"]
).columns

categorical_columns = X.select_dtypes(
    include=["object", "str", "category"]
).columns

# Numerical preprocessing
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# Create models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Decision Tree": DecisionTreeClassifier(
        max_depth=5,
        random_state=42,
        class_weight="balanced"
    )
}

trained_models = {}

for name, classifier in models.items():

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", classifier)
    ])

    pipeline.fit(X_train, y_train)

    trained_models[name] = pipeline

    print(name, "training completed!")
    
    # ==========================================
# PART 7: MODEL EVALUATION
# ==========================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

results = {}

for name, model in trained_models.items():

    predictions = model.predict(X_test)

    print("\nModel:", name)

    print("Accuracy:",
          accuracy_score(y_test, predictions))

    print("Precision:",
          precision_score(
              y_test, predictions, pos_label="Yes"
          ))

    print("Recall:",
          recall_score(
              y_test, predictions, pos_label="Yes"
          ))

    print("F1 Score:",
          f1_score(
              y_test, predictions, pos_label="Yes"
          ))

    print("\nClassification Report:")
    print(classification_report(y_test, predictions))

    print("Confusion Matrix:")
    print(confusion_matrix(
        y_test, predictions, labels=["No", "Yes"]
    ))

    probabilities = model.predict_proba(X_test)

    yes_index = list(model.classes_).index("Yes")

    auc = roc_auc_score(
        (y_test == "Yes").astype(int),
        probabilities[:, yes_index]
    )

    print("ROC-AUC:", auc)

    results[name] = f1_score(
        y_test, predictions, pos_label="Yes"
    )

# ==========================================
# PART 8: SAVE BEST MODEL
# ==========================================

import joblib

best_model_name = max(results, key=results.get)

best_model = trained_models[best_model_name]

joblib.dump(best_model, "best_attrition_model.pkl")

print("Best Model:", best_model_name)

print("Model Saved Successfully!")

# ==========================================
# PART 9: FEATURE IMPORTANCE ANALYSIS
# ==========================================

# Get feature names after preprocessing
feature_names = best_model.named_steps["preprocessing"].get_feature_names_out()

# Get trained classifier
final_model = best_model.named_steps["model"]

# Calculate feature importance
if hasattr(final_model, "feature_importances_"):
    importance_values = final_model.feature_importances_

elif hasattr(final_model, "coef_"):
    importance_values = abs(final_model.coef_[0])

# Create feature importance DataFrame
feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
})

# Sort features by importance
feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

# Display top 15 features
print("\nTop 15 Important Features:")
print(feature_importance.head(15))

# Save feature importance
feature_importance.to_csv(
    "feature_importance.csv",
    index=False
)
print("Model Saved Successfully!")

# PART 10: TEST SAVED MODEL

import joblib

# Load saved model
loaded_model = joblib.load("best_attrition_model.pkl")

# Select one employee
sample_employee = X_test.iloc[[0]]

# Predict attrition
prediction = loaded_model.predict(sample_employee)

print("Prediction:", prediction[0])
