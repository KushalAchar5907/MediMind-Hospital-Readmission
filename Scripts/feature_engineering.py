import os
import pandas as pd

# Dataset path
input_file = "Dataset/Cleaned/diabetic_data_outlier_treated.csv"

# Output folder
output_folder = "Data/Processed"
os.makedirs(output_folder, exist_ok=True)

# Load dataset
data = pd.read_csv(input_file)

print("FEATURE ENGINEERING")
print("----------------------------")

# 1. Create total visits
data["total_visits"] = (
    data["number_outpatient"] +
    data["number_emergency"] +
    data["number_inpatient"]
)

# 2. Create prior visits
data["prior_visits"] = (
    data["number_outpatient"] +
    data["number_emergency"]
)

# 3. Create medication changed feature
data["medication_changed"] = (
    data["change"] == "Ch"
).astype(int)

# 4. Create diabetes medication feature
data["diabetes_medication"] = (
    data["diabetesMed"] == "Yes"
).astype(int)

# 5. Create readmission target
data["readmission_target"] = (
    data["readmitted"] == "<30"
).astype(int)

# 6. Create length of stay target
data["los_target"] = data["time_in_hospital"]

# Display new features
new_features = [
    "total_visits",
    "prior_visits",
    "medication_changed",
    "diabetes_medication",
    "readmission_target",
    "los_target"
]

print("\nNew Features Created:")
print(data[new_features].head())

# Display target distribution
print("\nReadmission Target Distribution:")
print(data["readmission_target"].value_counts())

print("\nLength of Stay Statistics:")
print(data["los_target"].describe())

# Save feature-engineered dataset
output_file = os.path.join(
    output_folder,
    "diabetic_data_feature_engineered.csv"
)

data.to_csv(output_file, index=False)

print("\nFeature engineering completed!")
print("Total Records:", data.shape[0])
print("Total Columns:", data.shape[1])
print("Saved:", output_file)
