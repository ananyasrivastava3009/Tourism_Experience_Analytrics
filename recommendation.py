import pandas as pd

DATA_PATH = "outputs/final_tourism_data.csv"


def load_tourism_data():
    df = pd.read_csv(DATA_PATH)

    required = [
        "Attraction",
        "AttractionType",
        "AttractionCityName",
        "AttractionAddress",
        "Rating",
        "UserId"
    ]

    df = df.dropna(subset=required)

    return df


def recommend_attractions(city=None, category=None, top_n=5):

    df = load_tourism_data()

    # Calculate attraction ratings
    recommendations = (
        df.groupby(
            ["Attraction", "AttractionType",
             "AttractionCityName", "AttractionAddress"]
        )
        .agg(
            Average_Rating=("Rating", "mean"),
            Total_Reviews=("UserId", "count")
        )
        .reset_index()
    )

    # Filter by city
    if city:
        filtered = recommendations[
            recommendations["AttractionCityName"]
            .astype(str).str.lower() == city.lower()
        ]

        if not filtered.empty:
            recommendations = filtered

    # Filter by category
    if category:
        filtered = recommendations[
            recommendations["AttractionType"]
            .astype(str).str.lower() == category.lower()
        ]

        if not filtered.empty:
            recommendations = filtered

    # Sort by rating
    recommendations = recommendations.sort_values(
        by=["Average_Rating", "Total_Reviews"],
        ascending=False
    )

    return recommendations.head(top_n)


if __name__ == "__main__":

    print("TOURISM RECOMMENDATION SYSTEM")

    result = recommend_attractions(top_n=10)

    print(result.to_string(index=False))

    print("\nRecommendation System Working Successfully!")