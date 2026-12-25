import os
import pandas as pd

# Dataset paths
main_file = r"C:\Users\Kushal B\Desktop\Hospital_Readmission_Project_Final\Dataset\Raw\diabetic_data.csv"
mapping_file = r"C:\Users\Kushal B\Desktop\Hospital_Readmission_Project_Final\Dataset\Raw\IDS_mapping.csv"

# Check whether files exist
if os.path.exists(main_file) and os.path.exists(mapping_file):

    print("Both dataset files found!")

    # Load datasets
    data = pd.read_csv(main_file)
    mapping = pd.read_csv(mapping_file)

    print("\nMain Dataset Loaded Successfully")
    print("Total Records:", data.shape[0])
    print("Total Columns:", data.shape[1])

    print("\nMapping Dataset Loaded Successfully")
    print("Total Records:", mapping.shape[0])
    print("Total Columns:", mapping.shape[1])

else:
    print("Dataset files not found!")