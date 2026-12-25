import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

# Dataset path
input_file = "Data/Processed/diabetic_data_feature_engineered.csv"

# Output folders
model_folder = "Models/Classification"
result_folder = "Results/Model_Results"

os.makedirs(model_folder, exist_ok=True)
os.makedirs(result_folder, exist_ok=True)

# Load dataset
data = pd.read_csv(input_file)

print("CLASSIFICATION MODELLING")
print("------------------------------")

# Convert missing-value symbols
data.replace("?", pd.NA, inplace=True)

# Target column
target = "readmission_target"

# Remove target and identifier columns from input features
drop_columns = [
    "encounter_id",
    "patient_nbr",
    "readmitted",
    "readmission_target",
    "los_target"
]

X = data.drop(columns=drop_columns, errors="ignore")
y = data[target]

# Identify categorical columns
categorical_columns = X.select_dtypes(
    include=["object"]
).columns.tolist()

# Identify numerical columns
numerical_columns = X.select_dtypes(
    include=["number"]
).columns.tolist()

# Numerical preprocessing
numerical_pipeline = Pipeline([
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
    ("numerical", numerical_pipeline, numerical_columns),
    ("categorical", categorical_pipeline, categorical_columns)
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# Define three classification models
models = {
    "Logistic_Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Decision_Tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ),

    "Random_Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )
}

results = []

# Train and evaluate models
for name, model in models.items():

    print("\nTraining:", name)

    # Create complete pipeline
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    # Train model
    pipeline.fit(X_train, y_train)

    # Predictions
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    auc = roc_auc_score(y_test, probabilities)

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))
    print("ROC-AUC:", round(auc, 4))

    # Save model and preprocessing together
    model_path = os.path.join(
        model_folder,
        name + ".pkl"
    )

    joblib.dump(pipeline, model_path)

    # Store results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": auc
    })

# Save model comparison results
results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(
        result_folder,
        "classification_results.csv"
    ),
    index=False
)

print("\nCLASSIFICATION COMPLETED!")
print("\nModel Comparison:")
print(results_df.to_string(index=False))

print("\nAll models saved successfully!")