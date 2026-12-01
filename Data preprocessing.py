

import pandas as pd
import numpy as np


df = pd.read_csv("sepsis_icu_synthetic.csv")

print("Dataset Loaded Successfully!")
print("Dataset Shape:", df.shape)

# Step 2: Display Dataset Information
print("\nDataset Information:")
print(df.info())

# Step 3: Check Missing Values
print("\nMissing Values Before Handling:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nTotal Missing Values:",
      df.isnull().sum().sum())

# Step 4: Remove Duplicate Records
df.drop_duplicates(inplace=True)

print("\nDuplicate Records Removed!")


df.dropna(subset=["sepsis_label"], inplace=True)


numerical_columns = df.select_dtypes(
    include=np.number
).columns.tolist()

categorical_columns = df.select_dtypes(
    include=["object"]
).columns.tolist()


numerical_columns = [
    col for col in numerical_columns
    if col not in ["subject_id", "sepsis_label"]
]


for col in numerical_columns:
    df[col] = df[col].fillna(df[col].median())

print("\nNumerical Missing Values Handled!")


for col in categorical_columns:
    if df[col].notna().any():
        df[col] = df[col].fillna(
            df[col].mode()[0]
        )

print("Categorical Missing Values Handled!")


print("\nMissing Values After Handling:")
print(df.isnull().sum()[df.isnull().sum() > 0])

print("\nTotal Missing Values After Handling:",
      df.isnull().sum().sum())


df.to_csv("cleaned_sepsis_icu.csv", index=False)

print("\nCleaned Dataset Saved Successfully!")

print("\nFinal Dataset Shape:", df.shape)

print("\nDataset Handling Completed Successfully!")

