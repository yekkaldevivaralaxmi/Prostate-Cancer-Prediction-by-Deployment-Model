
import pandas as pd

# Load dataset
file_path = "prostate_cancer_synthetic_dataset_1000.csv"

data = pd.read_csv(file_path)

print("DATASET LOADED SUCCESSFULLY")

print("\nDataset Shape:")
print(data.shape)

print("\nColumn Names:")
print(data.columns.tolist())

print("\nFirst 5 Records:")
print(data.head())

print("\nMissing Values:")
print(data.isnull().sum())

print("\nDataset Information:")
print(data.info())
