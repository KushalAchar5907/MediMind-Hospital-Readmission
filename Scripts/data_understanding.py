import os
import pandas as pd

# Dataset paths
main_file = r"C:\Users\Kushal B\Desktop\Hospital_Readmission_Project_Final\Dataset\Raw\diabetic_data.csv"
mapping_file = r"C:\Users\Kushal B\Desktop\Hospital_Readmission_Project_Final\Dataset\Raw\IDS_mapping.csv"

# Output folder
output_folder = "Documentation/Data_Dictionary"
os.makedirs(output_folder, exist_ok=True)

# Load datasets
data = pd.read_csv(main_file)
mapping = pd.read_csv(mapping_file)

print("DATA UNDERSTANDING")
print("--------------------------")

# 1. Dataset shape
print("\n1. Dataset Information")
print("Total Records:", data.shape[0])
print("Total Columns:", data.shape[1])

# 2. Column information
print("\n2. Column Names")
print(data.columns.tolist())

# 3. Data types
print("\n3. Data Types")
print(data.dtypes)

# 4. Missing values
missing = data.isnull().sum() + (data == "?").sum()

missing_report = pd.DataFrame({
    "Column": data.columns,
    "Missing_Values": missing.values,
    "Missing_Percentage": (missing.values / len(data)) * 100
})

print("\n4. Missing Values")
print(missing_report.to_string(index=False))

# 5. Unique values
print("\n5. Unique Values")
unique_report = pd.DataFrame({
    "Column": data.columns,
    "Unique_Values": data.nunique().values
})

print(unique_report.to_string(index=False))

# 6. Data dictionary
data_dictionary = pd.DataFrame({
    "Column_Name": data.columns,
    "Data_Type": data.dtypes.astype(str).values,
    "Non_Null_Count": data.notnull().sum().values,
    "Unique_Values": data.nunique().values,
    "Missing_Values": missing.values
})

# Save reports
data_dictionary.to_csv(
    os.path.join(output_folder, "data_dictionary.csv"),
    index=False
)

missing_report.to_csv(
    os.path.join(output_folder, "missing_values_report.csv"),
    index=False
)

unique_report.to_csv(
    os.path.join(output_folder, "unique_values_report.csv"),
    index=False
)

# 7. Mapping dataset information
print("\n6. Mapping Dataset")
print("Total Records:", mapping.shape[0])
print("Total Columns:", mapping.shape[1])
print(mapping.head())

print("\nReports saved successfully!")