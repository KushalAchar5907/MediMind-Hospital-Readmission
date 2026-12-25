import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Dataset path
input_file = "Data/Processed/diabetic_data_feature_engineered.csv"

# Output folders
model_folder = "Models/Regression"
result_folder = "Results/Model_Results"

os.makedirs(model_folder, exist_ok=True)
os.makedirs(result_folder, exist_ok=True)

# Load dataset
data = pd.read_csv(input_file)

print("REGRESSION MODELLING")
print("----------------------------")

# Handle missing-value symbols
data.replace("?", pd.NA, inplace=True)

# Target column
target = "los_target"

# Select information available at admission
input_columns = [
    "race",
    "gender",
    "age",
    "admission_type_id",
    "admission_source_id",
    "payer_code",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "total_visits",
    "prior_visits"
]

X = data[input_columns]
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
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# Define regression models
models = {
    "Linear_Regression": LinearRegression(),

    "Decision_Tree": DecisionTreeRegressor(
        max_depth=12,
        random_state=42
    ),

    "Random_Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        random_state=42,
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

    # Predict values
    predictions = pipeline.predict(X_test)

    # Calculate metrics
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, predictions)

    print("MAE:", round(mae, 4))
    print("MSE:", round(mse, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

    # Save model and preprocessing together
    model_path = os.path.join(
        model_folder,
        name + ".pkl"
    )

    joblib.dump(pipeline, model_path)

    # Store results
    results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2_Score": r2
    })

# Save comparison results
results_df = pd.DataFrame(results)

results_df.to_csv(
    os.path.join(
        result_folder,
        "regression_results.csv"
    ),
    index=False
)

print("\nREGRESSION COMPLETED!")

print("\nModel Comparison:")
print(results_df.to_string(index=False))

print("\nAll regression models saved successfully!")