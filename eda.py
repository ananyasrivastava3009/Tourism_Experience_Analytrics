import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "outputs" / "final_tourism_data.csv"
EDA_FOLDER = BASE_DIR / "outputs" / "eda"

EDA_FOLDER.mkdir(parents=True, exist_ok=True)

# Load final dataset
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("TOURISM EXPERIENCE ANALYTICS - EDA REPORT")
print("=" * 60)

print("\nDataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe(include="all").to_string())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

# Find columns safely
def find_column(names):
    lookup = {str(c).lower(): c for c in df.columns}
    for name in names:
        if name.lower() in lookup:
            return lookup[name.lower()]
    return None


# 1. Visit Mode Analysis
visit_col = find_column(["VisitModeName", "VisitMode"])

if visit_col:
    plt.figure(figsize=(9, 5))
    df[visit_col].value_counts().plot(
        kind="bar", title="User Visit Mode Distribution"
    )
    plt.xlabel("Visit Mode")
    plt.ylabel("Number of Visits")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(EDA_FOLDER / "visit_mode.png")
    plt.close()

# 2. Popular Attractions
attraction_col = find_column(["Attraction"])

if attraction_col:
    plt.figure(figsize=(10, 6))
    df[attraction_col].value_counts().head(10).sort_values().plot(
        kind="barh", title="Top 10 Popular Attractions"
    )
    plt.xlabel("Number of Visits")
    plt.tight_layout()
    plt.savefig(EDA_FOLDER / "popular_attractions.png")
    plt.close()

# 3. User Continent Distribution
continent_col = find_column(["Continent"])

if continent_col:
    plt.figure(figsize=(9, 5))
    df[continent_col].value_counts().plot(
        kind="bar", title="Users by Continent"
    )
    plt.xlabel("Continent")
    plt.ylabel("Number of Users/Records")
    plt.xticks(rotation=30)
    plt.tight_layout()
    plt.savefig(EDA_FOLDER / "continent_distribution.png")
    plt.close()

# 4. Rating Distribution
rating_col = find_column(["Rating"])

if rating_col:
    plt.figure(figsize=(8, 5))
    df[rating_col].dropna().hist(bins=5, edgecolor="black")
    plt.title("Tourist Attraction Rating Distribution")
    plt.xlabel("Rating")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(EDA_FOLDER / "rating_distribution.png")
    plt.close()

# 5. Country Analysis
country_col = find_column(["Country", "CountryName"])

if country_col:
    plt.figure(figsize=(10, 6))
    df[country_col].value_counts().head(10).sort_values().plot(
        kind="barh", title="Top 10 Countries by Visits"
    )
    plt.xlabel("Number of Records")
    plt.tight_layout()
    plt.savefig(EDA_FOLDER / "top_countries.png")
    plt.close()

# 6. Average Attraction Ratings
if attraction_col and rating_col:
    avg_rating = (
        df.groupby(attraction_col)[rating_col]
        .mean()
        .sort_values(ascending=False)
        .head(10)
    )

    print("\nTop 10 Attractions by Average Rating:")
    print(avg_rating)

    plt.figure(figsize=(10, 6))
    avg_rating.sort_values().plot(kind="barh")
    plt.title("Top 10 Attractions by Average Rating")
    plt.xlabel("Average Rating")
    plt.tight_layout()
    plt.savefig(EDA_FOLDER / "average_attraction_rating.png")
    plt.close()

print("\n" + "=" * 60)
print("EDA ANALYSIS COMPLETED SUCCESSFULLY!")
print("Charts saved in:", EDA_FOLDER)
print("=" * 60)