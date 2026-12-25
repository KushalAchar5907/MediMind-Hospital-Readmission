import os
import pandas as pd
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RESULTS = os.path.join(ROOT, "Results")
COMPARISON = os.path.join(RESULTS, "Model_Comparison")
MODEL_RESULTS = os.path.join(RESULTS, "Model_Results")

os.makedirs(COMPARISON, exist_ok=True)

# Load original results
class_original = pd.read_csv(
    os.path.join(MODEL_RESULTS, "classification_results.csv")
)

reg_original = pd.read_csv(
    os.path.join(MODEL_RESULTS, "regression_results.csv")
)

# Load tuned results
class_tuned = pd.read_csv(
    os.path.join(COMPARISON, "classification_tuned_results.csv")
)

reg_tuned = pd.read_csv(
    os.path.join(COMPARISON, "regression_tuned_results.csv")
)

# Identify model types
class_original["Type"] = "Original"
class_tuned["Type"] = "Tuned"

reg_original["Type"] = "Original"
reg_tuned["Type"] = "Tuned"

# Combine classification results
classification = pd.concat(
    [class_original, class_tuned],
    ignore_index=True
)

# Combine regression results
regression = pd.concat(
    [reg_original, reg_tuned],
    ignore_index=True
)

# Save comparison results
classification.to_csv(
    os.path.join(COMPARISON, "final_classification_comparison.csv"),
    index=False
)

regression.to_csv(
    os.path.join(COMPARISON, "final_regression_comparison.csv"),
    index=False
)

# Find best classification model using F1 score
best_classification = classification.loc[
    classification["F1_Score"].idxmax()
]

# Find best regression model using MAE
best_regression = regression.loc[
    regression["MAE"].idxmin()
]

# Display classification results
print("\n========== CLASSIFICATION COMPARISON ==========")
print(classification)

print("\nBest Classification Model:")
print(best_classification)

# Display regression results
print("\n========== REGRESSION COMPARISON ==========")
print(regression)

print("\nBest Regression Model:")
print(best_regression)

# Classification comparison chart
classification.pivot(
    index="Model",
    columns="Type",
    values="F1_Score"
).plot(kind="bar", figsize=(10, 5))

plt.title("Classification Model Comparison - F1 Score")
plt.ylabel("F1 Score")
plt.tight_layout()

plt.savefig(
    os.path.join(COMPARISON, "classification_comparison.png")
)

plt.close()

# Regression comparison chart
regression.pivot(
    index="Model",
    columns="Type",
    values="MAE"
).plot(kind="bar", figsize=(10, 5))

plt.title("Regression Model Comparison - MAE")
plt.ylabel("Mean Absolute Error")
plt.tight_layout()

plt.savefig(
    os.path.join(COMPARISON, "regression_comparison.png")
)

plt.close()

# Save best model summary
summary = pd.DataFrame([
    {
        "Task": "Classification",
        "Best Model": best_classification["Model"],
        "Metric": "F1 Score",
        "Value": best_classification["F1_Score"],
        "Type": best_classification["Type"]
    },
    {
        "Task": "Regression",
        "Best Model": best_regression["Model"],
        "Metric": "MAE",
        "Value": best_regression["MAE"],
        "Type": best_regression["Type"]
    }
])

summary.to_csv(
    os.path.join(COMPARISON, "best_model_summary.csv"),
    index=False
)

print("\n======================================")
print("STAGE 12 COMPLETED SUCCESSFULLY!")
print("======================================")

print("\nAll comparison files and charts saved.")
