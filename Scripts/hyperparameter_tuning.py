import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score
)

# 1. PATHS

base_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

data_path = os.path.join(
    base_path, "Data", "Processed",
    "diabetic_data_feature_engineered.csv"
)

classification_path = os.path.join(
    base_path, "Models", "Classification"
)

regression_path = os.path.join(
    base_path, "Models", "Regression"
)

results_path = os.path.join(
    base_path, "Results", "Model_Comparison"
)

os.makedirs(classification_path, exist_ok=True)
os.makedirs(regression_path, exist_ok=True)
os.makedirs(results_path, exist_ok=True)


# 2. LOAD DATASET

df = pd.read_csv(data_path, low_memory=False)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# 3. PREPROCESSING FUNCTION

def create_preprocessor(X):

    numerical_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    return preprocessor


# 4. CLASSIFICATION

print("\n========== CLASSIFICATION TUNING ==========")

X_class = df.drop(
    columns=[
        "encounter_id",
        "patient_nbr",
        "readmitted",
        "readmission_target",
        "los_target"
    ],
    errors="ignore"
)

y_class = df["readmission_target"]

X_train, X_test, y_train, y_test = train_test_split(
    X_class,
    y_class,
    test_size=0.20,
    random_state=42,
    stratify=y_class
)

preprocessor = create_preprocessor(X_train)

classification_models = {

    "Logistic_Regression": (
        LogisticRegression(
            class_weight="balanced",
            max_iter=2000
        ),
        {
            "model__C": [0.01, 0.1, 1, 10, 100],
            "model__solver": ["liblinear"]
        }
    ),

    "Decision_Tree": (
        DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42
        ),
        {
            "model__max_depth": [5, 10, 15, 20, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 5, 10],
            "model__criterion": ["gini", "entropy"]
        }
    ),

    "Random_Forest": (
        RandomForestClassifier(
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),
        {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [10, 15, 20, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 5]
        }
    )
}

classification_results = []

for name, (model, parameters) in classification_models.items():

    print("\nTuning:", name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    total_combinations = 1

    for values in parameters.values():
        total_combinations *= len(values)

    search = RandomizedSearchCV(
        pipeline,
        parameters,
        n_iter=min(8, total_combinations),
        cv=3,
        scoring="f1",
        random_state=42,
        n_jobs=-1,
        error_score="raise"
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    predictions = best_model.predict(X_test)
    probabilities = best_model.predict_proba(X_test)[:, 1]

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
    roc_auc = roc_auc_score(y_test, probabilities)

    classification_results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": roc_auc,
        "Best_Parameters": str(search.best_params_)
    })

    joblib.dump(
        best_model,
        os.path.join(
            classification_path,
            name + "_Tuned.pkl"
        )
    )

    print("Best F1 Score:", search.best_score_)
    print("Test F1 Score:", f1)
    print("Best Parameters:", search.best_params_)


classification_df = pd.DataFrame(classification_results)

classification_df.to_csv(
    os.path.join(
        results_path,
        "classification_tuned_results.csv"
    ),
    index=False
)


# 5. REGRESSION

print("\n========== REGRESSION TUNING ==========")

regression_features = [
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

X_reg = df[regression_features]
y_reg = df["los_target"]

X_train, X_test, y_train, y_test = train_test_split(
    X_reg,
    y_reg,
    test_size=0.20,
    random_state=42
)

preprocessor = create_preprocessor(X_train)

regression_models = {

    "Linear_Regression": (
        LinearRegression(),
        {
            "model__fit_intercept": [True, False]
        }
    ),

    "Decision_Tree": (
        DecisionTreeRegressor(random_state=42),
        {
            "model__max_depth": [5, 10, 15, 20, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 5, 10]
        }
    ),

    "Random_Forest": (
        RandomForestRegressor(
            random_state=42,
            n_jobs=-1
        ),
        {
            "model__n_estimators": [100, 200, 300],
            "model__max_depth": [10, 15, 20, None],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 5]
        }
    )
}

regression_results = []

for name, (model, parameters) in regression_models.items():

    print("\nTuning:", name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    total_combinations = 1

    for values in parameters.values():
        total_combinations *= len(values)

    search = RandomizedSearchCV(
        pipeline,
        parameters,
        n_iter=min(8, total_combinations),
        cv=3,
        scoring="neg_mean_absolute_error",
        random_state=42,
        n_jobs=-1,
        error_score="raise"
    )

    search.fit(X_train, y_train)

    best_model = search.best_estimator_

    predictions = best_model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = mse ** 0.5
    r2 = r2_score(y_test, predictions)

    regression_results.append({
        "Model": name,
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2_Score": r2,
        "Best_Parameters": str(search.best_params_)
    })

    joblib.dump(
        best_model,
        os.path.join(
            regression_path,
            name + "_Tuned.pkl"
        )
    )

    print("Best MAE:", -search.best_score_)
    print("Test MAE:", mae)
    print("Best Parameters:", search.best_params_)


regression_df = pd.DataFrame(regression_results)

regression_df.to_csv(
    os.path.join(
        results_path,
        "regression_tuned_results.csv"
    ),
    index=False
)


# 6. FINAL SUMMARY

print("\n========== TUNING COMPLETED ==========")

print("\nClassification Results:")
print(classification_df.to_string(index=False))

print("\nRegression Results:")
print(regression_df.to_string(index=False))

print("\nAll tuned models and results saved successfully!")
