import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Dataset path
input_file = "Data/Processed/diabetic_data_feature_engineered.csv"

# Output folder
output_folder = "Results/EDA_Graphs"
os.makedirs(output_folder, exist_ok=True)

# Load dataset
data = pd.read_csv(input_file)

print("EXPLORATORY DATA ANALYSIS")
print("------------------------------")

# 1. Dataset information
print("\nDataset Shape:")
print(data.shape)

print("\nStatistical Summary:")
print(data.describe())

# 2. Univariate Analysis

# Distribution of hospital stay
plt.figure(figsize=(8, 5))
sns.histplot(data["time_in_hospital"], bins=14)
plt.title("Distribution of Hospital Stay")
plt.xlabel("Days in Hospital")
plt.ylabel("Number of Patients")
plt.savefig(output_folder + "/hospital_stay.png")
plt.close()

# Distribution of readmission
plt.figure(figsize=(7, 5))
sns.countplot(data=data, x="readmission_target")
plt.title("Readmission Distribution")
plt.xlabel("Readmission Within 30 Days (1 = Yes)")
plt.ylabel("Number of Patients")
plt.savefig(output_folder + "/readmission_distribution.png")
plt.close()

# 3. Bivariate Analysis

# Hospital stay vs readmission
plt.figure(figsize=(8, 5))
sns.boxplot(
    data=data,
    x="readmission_target",
    y="time_in_hospital"
)
plt.title("Hospital Stay vs Readmission")
plt.xlabel("Readmission Within 30 Days")
plt.ylabel("Hospital Stay (Days)")
plt.savefig(output_folder + "/stay_vs_readmission.png")
plt.close()

# Number of inpatient visits vs readmission
plt.figure(figsize=(8, 5))
sns.boxplot(
    data=data,
    x="readmission_target",
    y="number_inpatient"
)
plt.title("Previous Inpatient Visits vs Readmission")
plt.xlabel("Readmission Within 30 Days")
plt.ylabel("Previous Inpatient Visits")
plt.savefig(output_folder + "/inpatient_vs_readmission.png")
plt.close()

# 4. Multivariate Analysis

# Correlation heatmap
numerical_data = data.select_dtypes(include="number")

plt.figure(figsize=(14, 10))
sns.heatmap(
    numerical_data.corr(),
    cmap="coolwarm",
    annot=False
)
plt.title("Correlation Heatmap")
plt.savefig(output_folder + "/correlation_heatmap.png")
plt.close()

# 5. Medication analysis
plt.figure(figsize=(8, 5))
sns.countplot(
    data=data,
    x="medication_changed",
    hue="readmission_target"
)
plt.title("Medication Changes vs Readmission")
plt.xlabel("Medication Changed")
plt.ylabel("Number of Patients")
plt.savefig(output_folder + "/medication_analysis.png")
plt.close()

print("\nEDA completed successfully!")
print("Total graphs generated: 6")
print("Graphs saved in:", output_folder)
