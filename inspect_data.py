import pandas as pd
from pathlib import Path

# Project directories
DATA_FOLDER = Path("data")
OUTPUT_FOLDER = Path("outputs")

OUTPUT_FOLDER.mkdir(exist_ok=True)

# Find Excel files
excel_files = list(DATA_FOLDER.glob("*.xlsx"))

print("=" * 60)
print("TOURISM EXPERIENCE ANALYTICS")
print("DATASET INSPECTION REPORT")
print("=" * 60)

if len(excel_files) == 0:
    print("ERROR: No Excel files found!")
    raise SystemExit

print(f"\nTotal Excel files found: {len(excel_files)}")

datasets = {}
report = []

# Read and inspect each Excel file
for file in excel_files:

    print("\n" + "=" * 60)
    print(f"DATASET: {file.name}")
    print("=" * 60)

    try:
        df = pd.read_excel(file, engine="openpyxl")

        # Store dataset
        dataset_name = file.stem
        datasets[dataset_name] = df

        print("\nShape (Rows, Columns):", df.shape)

        print("\nColumn Names:")
        print(df.columns.tolist())

        print("\nData Types:")
        print(df.dtypes)

        print("\nMissing Values:")
        print(df.isnull().sum())

        print("\nDuplicate Rows:")
        print(df.duplicated().sum())

        print("\nFirst 5 Rows:")
        print(df.head())

        report.append({
            "Dataset": file.name,
            "Rows": df.shape[0],
            "Columns": df.shape[1],
            "Missing_Values": int(df.isnull().sum().sum()),
            "Duplicate_Rows": int(df.duplicated().sum())
        })

    except Exception as e:
        print(f"ERROR reading {file.name}: {e}")

# Generate report
report_df = pd.DataFrame(report)

report_path = OUTPUT_FOLDER / "data_quality_report.csv"
report_df.to_csv(report_path, index=False)

print("\n" + "=" * 60)
print("DATASET INSPECTION COMPLETED!")
print("=" * 60)

print(report_df.to_string(index=False))

print("\nReport saved:", report_path)