import os
import pandas as pd

# Dataset path
input_file = "Dataset/Cleaned/diabetic_data_cleaned.csv"

# Output folder
output_folder = "Results/Outlier_Results"
os.makedirs(output_folder, exist_ok=True)

# Load cleaned dataset
data = pd.read_csv(input_file)

print("OUTLIER DETECTION AND TREATMENT")
print("--------------------------------")

# Numerical columns selected for outlier analysis
columns = [
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_outpatient",
    "number_emergency",
    "number_inpatient",
    "number_diagnoses"
]

# Store outlier information
results = []

# Detect outliers using IQR
for column in columns:

    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR

    outliers = data[
        (data[column] < lower_limit) |
        (data[column] > upper_limit)
    ]

    results.append({
        "Column": column,
        "Q1": Q1,
        "Q3": Q3,
        "IQR": IQR,
        "Lower_Limit": lower_limit,
        "Upper_Limit": upper_limit,
        "Outlier_Count": len(outliers)
    })

    print("\nColumn:", column)
    print("Outliers:", len(outliers))

# Create outlier report
outlier_report = pd.DataFrame(results)

outlier_report.to_csv(
    os.path.join(output_folder, "outlier_report.csv"),
    index=False
)

# Treat outliers using IQR capping
for column in columns:

    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit = max(0, Q1 - 1.5 * IQR)
    upper_limit = Q3 + 1.5 * IQR

    data[column] = data[column].clip(
        lower=lower_limit,
        upper=upper_limit
    )

# Save dataset after outlier treatment
data.to_csv(
    "Dataset/Cleaned/diabetic_data_outlier_treated.csv",
    index=False
)

print("\nOutlier report generated successfully!")
print("Outlier-treated dataset saved successfully!")
