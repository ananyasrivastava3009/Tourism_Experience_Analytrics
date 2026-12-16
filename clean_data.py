import pandas as pd
from pathlib import Path

# ==========================================
# 1. PROJECT PATHS
# ==========================================

DATA = Path("data")
OUTPUT = Path("outputs")
OUTPUT.mkdir(exist_ok=True)

# ==========================================
# 2. LOAD ALL DATASETS
# ==========================================

print("\nTOURISM EXPERIENCE ANALYTICS")
print("DATA CLEANING AND PREPROCESSING")
print("=" * 60)

files = {
    "City": "City.xlsx",
    "Continent": "Continent.xlsx",
    "Country": "Country.xlsx",
    "Item": "Item.xlsx",
    "Mode": "Mode.xlsx",
    "Region": "Region.xlsx",
    "Transaction": "Transaction.xlsx",
    "Type": "Type.xlsx",
    "User": "User.xlsx"
}

data = {}

for name, filename in files.items():
    data[name] = pd.read_excel(
        DATA / filename,
        engine="openpyxl"
    )
    print(f"{name}: Loaded {data[name].shape}")

# ==========================================
# 3. REMOVE EXACT DUPLICATES
# ==========================================

print("\nRemoving exact duplicate rows...")

for name, df in data.items():
    before = len(df)
    data[name] = df.drop_duplicates().copy()
    removed = before - len(data[name])
    print(f"{name}: {removed} duplicates removed")

# ==========================================
# 4. CLEAN TEXT COLUMNS
# ==========================================

print("\nCleaning text columns...")

for name, df in data.items():

    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].apply(
            lambda x: x.strip() if isinstance(x, str) else x
        )

# ==========================================
# 5. HANDLE DATA TYPES
# ==========================================

print("\nChecking numeric columns...")

for name in ["Transaction", "User", "City",
             "Country", "Region", "Continent",
             "Item", "Mode", "Type"]:

    for col in data[name].columns:
        if col.endswith("Id") or col in [
            "VisitYear", "VisitMonth", "Rating"
        ]:
            data[name][col] = pd.to_numeric(
                data[name][col], errors="coerce"
            )

# ==========================================
# 6. CHECK MISSING VALUES
# ==========================================

print("\nMissing Values After Cleaning:")

for name, df in data.items():
    print(f"\n{name}:")
    print(df.isnull().sum())

# ==========================================
# 7. VALIDATE IMPORTANT DATA
# ==========================================

print("\nValidating transaction data...")

transaction = data["Transaction"]

if "Rating" in transaction.columns:
    invalid_rating = (
        ~transaction["Rating"].between(1, 5)
        & transaction["Rating"].notna()
    )
    print("Invalid ratings:", invalid_rating.sum())

if "VisitMonth" in transaction.columns:
    invalid_month = (
        ~transaction["VisitMonth"].between(1, 12)
        & transaction["VisitMonth"].notna()
    )
    print("Invalid visit months:", invalid_month.sum())

# ==========================================
# 8. CHECK PRIMARY KEY DUPLICATES
# ==========================================

keys = {
    "City": "CityId",
    "Continent": "ContinentId",
    "Country": "CountryId",
    "Item": "AttractionId",
    "Mode": "VisitModeId",
    "Region": "RegionId",
    "Type": "AttractionTypeId",
    "User": "UserId",
    "Transaction": "TransactionId"
}

print("\nChecking duplicate IDs...")

for name, key in keys.items():
    duplicate_count = data[name][key].duplicated().sum()
    print(f"{name} duplicate IDs: {duplicate_count}")

    if duplicate_count > 0:
        raise ValueError(
            f"Duplicate primary keys found in {name}. "
            "Check the dataset before merging."
        )

# ==========================================
# 9. CREATE CLEANED DATASETS
# ==========================================

for name, df in data.items():
    df.to_csv(
        OUTPUT / f"cleaned_{name.lower()}.csv",
        index=False
    )

print("\nCleaned datasets saved successfully!")

# ==========================================
# 10. MERGE USER LOCATION DATA
# ==========================================

print("\nCreating user location dataset...")

users = data["User"].copy()

users = users.merge(
    data["Continent"],
    on="ContinentId",
    how="left",
    validate="many_to_one"
)

users = users.merge(
    data["Region"],
    on="RegionId",
    how="left",
    validate="many_to_one"
)

users = users.merge(
    data["Country"],
    on="CountryId",
    how="left",
    validate="many_to_one",
    suffixes=("", "_Country")
)

city = data["City"][["CityId", "CityName"]].copy()

users = users.merge(
    city,
    on="CityId",
    how="left",
    validate="many_to_one"
)

# ==========================================
# 11. MERGE ATTRACTION INFORMATION
# ==========================================

print("\nCreating attraction dataset...")

attractions = data["Item"].copy()

attractions = attractions.merge(
    data["Type"],
    on="AttractionTypeId",
    how="left",
    validate="many_to_one"
)

attraction_city = data["City"][
    ["CityId", "CityName"]
].rename(columns={
    "CityId": "AttractionCityId",
    "CityName": "AttractionCityName"
})

attractions = attractions.merge(
    attraction_city,
    on="AttractionCityId",
    how="left",
    validate="many_to_one"
)

# ==========================================
# 12. CREATE FINAL CONSOLIDATED DATASET
# ==========================================

print("\nMerging transaction, user and attraction data...")

final_data = data["Transaction"].copy()

# User information
final_data = final_data.merge(
    users,
    on="UserId",
    how="left",
    validate="many_to_one"
)

# Attraction information
final_data = final_data.merge(
    attractions,
    on="AttractionId",
    how="left",
    validate="many_to_one"
)

# Visit mode information
mode = data["Mode"].rename(columns={
    "VisitMode": "VisitModeName"
})

final_data = final_data.merge(
    mode,
    left_on="VisitMode",
    right_on="VisitModeId",
    how="left",
    validate="many_to_one"
)

# ==========================================
# 13. SAVE FINAL DATASET
# ==========================================

final_path = OUTPUT / "final_tourism_data.csv"

final_data.to_csv(final_path, index=False)

print("\n" + "=" * 60)
print("DATA CLEANING AND MERGING COMPLETED!")
print("=" * 60)

print("\nFinal Dataset Shape:", final_data.shape)

print("\nFinal Columns:")
print(final_data.columns.tolist())

print("\nRemaining Missing Values:")
print(final_data.isnull().sum())

print("\nFinal Dataset saved at:", final_path)

print("\nSTEP 3 COMPLETED!")