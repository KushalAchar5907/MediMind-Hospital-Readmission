import os
import pandas as pd
from scipy.stats import chi2_contingency, ttest_ind

# Dataset path
input_file = "Data/Processed/diabetic_data_feature_engineered.csv"

# Output folder
output_folder = "Results/Hypothesis_Results"
os.makedirs(output_folder, exist_ok=True)

# Load dataset
data = pd.read_csv(input_file)

print("HYPOTHESIS TESTING")
print("----------------------------")

alpha = 0.05

results = []

# --------------------------------
# TEST 1: CHI-SQUARE TEST
# Medication Changes vs Readmission
# --------------------------------

table = pd.crosstab(
    data["medication_changed"],
    data["readmission_target"]
)

chi2, p_value, dof, expected = chi2_contingency(table)

print("\nTEST 1: Chi-Square Test")
print("Chi-Square Value:", chi2)
print("P-Value:", p_value)

if p_value < alpha:
    decision = "Reject Null Hypothesis"
    conclusion = "Medication changes are associated with readmission."
else:
    decision = "Fail to Reject Null Hypothesis"
    conclusion = "Insufficient evidence of an association."

print("Decision:", decision)
print("Conclusion:", conclusion)

results.append({
    "Test": "Chi-Square",
    "Variables": "Medication Changes vs Readmission",
    "Statistic": chi2,
    "P_Value": p_value,
    "Decision": decision,
    "Conclusion": conclusion
})

# --------------------------------
# TEST 2: WELCH'S T-TEST
# Previous Inpatient Visits vs Readmission
# --------------------------------

group_0 = data.loc[
    data["readmission_target"] == 0,
    "number_inpatient"
].dropna()

group_1 = data.loc[
    data["readmission_target"] == 1,
    "number_inpatient"
].dropna()

t_stat, p_value = ttest_ind(
    group_0,
    group_1,
    equal_var=False
)

print("\nTEST 2: Welch's T-Test")
print("T-Statistic:", t_stat)
print("P-Value:", p_value)

if p_value < alpha:
    decision = "Reject Null Hypothesis"
    conclusion = "Average previous inpatient visits differ between the groups."
else:
    decision = "Fail to Reject Null Hypothesis"
    conclusion = "Insufficient evidence of a difference."

print("Decision:", decision)
print("Conclusion:", conclusion)

results.append({
    "Test": "Welch's T-Test",
    "Variables": "Previous Inpatient Visits vs Readmission",
    "Statistic": t_stat,
    "P_Value": p_value,
    "Decision": decision,
    "Conclusion": conclusion
})

# --------------------------------
# SAVE RESULTS
# --------------------------------

report = pd.DataFrame(results)

report.to_csv(
    os.path.join(output_folder, "hypothesis_results.csv"),
    index=False
)

print("\nHypothesis testing completed!")
print("Results saved successfully!")