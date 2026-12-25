import os
import pandas as pd
import numpy as np

# Dataset paths
main_file = r"C:\Users\Kushal B\Desktop\Hospital_Readmission_Project_Final\Dataset\Raw\diabetic_data.csv"

# Output folder
output_folder = "Dataset/Cleaned"
os.makedirs(output_folder, exist_ok=True)

# Load original dataset
data = pd.read_csv(main_file)

print("DATA PREPROCESSING")
print("----------------------------")

# Original dataset information
original_rows = data.shape[0]
original_columns = data.shape[1]

print("\nOriginal Records:", original_rows)
print("Original Columns:", original_columns)

# Step 1: Handle missing-value symbols
data.replace("?", np.nan, inplace=True)

print("\nMissing-value symbols converted successfully!")

# Step 2: Count missing values
missing_before = data.isnull().sum().sum()

print("Total Missing Values:", missing_before)

# Step 3: Identify exact duplicate records
duplicate_count = data.duplicated().sum()

print("\nDuplicate Records:", duplicate_count)

# Step 4: Remove exact duplicate records
data.drop_duplicates(inplace=True)

print("Duplicate Records Removed:", duplicate_count)

# Step 5: Check cleaned dataset
cleaned_rows = data.shape[0]
cleaned_columns = data.shape[1]

missing_after = data.isnull().sum().sum()

print("\nCleaned Records:", cleaned_rows)
print("Cleaned Columns:", cleaned_columns)
print("Remaining Missing Values:", missing_after)

# Step 6: Generate missing-value report
missing_report = pd.DataFrame({
    "Column": data.columns,
    "Missing_Values": data.isnull().sum().values,
    "Missing_Percentage": (
        data.isnull().sum().values / len(data)
    ) * 100
})

missing_report.to_csv(
    os.path.join(output_folder, "missing_values_after_cleaning.csv"),
    index=False
)

# Step 7: Save cleaned dataset
cleaned_file = os.path.join(
    output_folder, "diabetic_data_cleaned.csv"
)

data.to_csv(cleaned_file, index=False)

# Step 8: Save cleaning summary
summary = pd.DataFrame({
    "Description": [
        "Original Records",
        "Original Columns",
        "Duplicate Records Found",
        "Duplicate Records Removed",
        "Cleaned Records",
        "Cleaned Columns",
        "Missing Values Before Cleaning",
        "Missing Values After Cleaning"
    ],
    "Value": [
        original_rows,
        original_columns,
        duplicate_count,
        duplicate_count,
        cleaned_rows,
        cleaned_columns,
        missing_before,
        missing_after
    ]
})

summary.to_csv(
    os.path.join(output_folder, "cleaning_summary.csv"),
    index=False
)

print("\nCleaned dataset and reports saved successfully!")