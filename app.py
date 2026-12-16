import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from recommendation import recommend_attractions, load_tourism_data

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide"
)

# ==========================================
# 2. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "outputs" / "final_tourism_data.csv"
MODEL_DIR = BASE_DIR / "models"

RATING_MODEL_PATH = MODEL_DIR / "rating_regression.pkl"
VISIT_MODEL_PATH = MODEL_DIR / "visit_mode_classifier.pkl"


# ==========================================
# 3. LOAD DATA AND MODELS
# ==========================================

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_resource
def load_models():
    rating_model = joblib.load(RATING_MODEL_PATH)
    visit_model = joblib.load(VISIT_MODEL_PATH)

    return rating_model, visit_model


st.title("🌍 Tourism Experience Analytics")
st.write(
    "An AI and Machine Learning Based Tourism "
    "Experience Analysis and Prediction Platform."
)

try:
    df = load_data()
    rating_model, visit_model = load_models()

except FileNotFoundError as e:
    st.error(f"Required file not found: {e}")
    st.stop()

except Exception as e:
    st.error(f"Error loading data or models: {e}")
    st.stop()


# ==========================================
# 4. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a Page",
    [
        "Home",
        "Dataset Overview",
        "Data Visualization",
        "Rating Prediction",
        "Visit Mode Prediction",
        "Recommendation System",
        "Model Information"
    ]
)


# ==========================================
# 5. HOME PAGE
# ==========================================

if page == "Home":

    st.header("Welcome to Tourism Analytics")

    st.write(
        """
        This platform analyzes tourism transaction data
        and uses Machine Learning to predict tourist ratings
        and tourist visit modes.
        """
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Records", f"{len(df):,}")

    with col2:
        st.metric("Total Features", len(df.columns))

    with col3:
        st.metric("Missing Values", int(df.isnull().sum().sum()))

    st.divider()

    st.subheader("Project Objectives")

    st.write("""
    1. Analyze tourism transaction data.
    2. Understand tourist visiting patterns.
    3. Predict tourism attraction ratings.
    4. Classify tourist visit modes.
    5. Generate useful tourism insights.
    """)

    st.subheader("Available Machine Learning Models")

    st.success("Random Forest Regression Model: Loaded")

    st.success("Random Forest Classification Model: Loaded")


# ==========================================
# 6. DATASET OVERVIEW
# ==========================================

elif page == "Dataset Overview":

    st.header("Dataset Overview")

    st.subheader("Dataset Information")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Rows", df.shape[0])

    with col2:
        st.metric("Columns", df.shape[1])

    st.subheader("Dataset Preview")

    st.dataframe(df.head(20), use_container_width=True)

    st.subheader("Column Names")

    st.write(list(df.columns))

    st.subheader("Missing Values")

    missing = df.isnull().sum()

    missing_df = pd.DataFrame({
        "Column": missing.index,
        "Missing Values": missing.values
    })

    st.dataframe(missing_df, use_container_width=True)

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(include="all").transpose(),
        use_container_width=True
    )


# ==========================================
# 7. DATA VISUALIZATION
# ==========================================

elif page == "Data Visualization":

    st.header("Tourism Data Visualization")

    numeric_columns = df.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    st.subheader("Numerical Data Distribution")

    if numeric_columns:

        selected_column = st.selectbox(
            "Select Numerical Column",
            numeric_columns
        )

        st.bar_chart(
            df[selected_column].dropna().value_counts().sort_index()
        )

    st.divider()

    st.subheader("Categorical Data Analysis")

    if categorical_columns:

        selected_category = st.selectbox(
            "Select Categorical Column",
            categorical_columns
        )

        category_counts = (
            df[selected_category]
            .value_counts()
            .head(10)
        )

        st.bar_chart(category_counts)

    else:
        st.info("No categorical columns available.")


# ==========================================
# 8. INPUT FORM FUNCTION
# ==========================================

def create_input(model, target, form_name):

    features = getattr(model, "feature_names_in_", None)

    if features is None:

        features = [
            col for col in df.columns
            if col not in ["Rating", "VisitMode", "VisitModeName"]
            and not col.lower().endswith("id")
        ]

    else:
        features = list(features)

    missing_features = [
        col for col in features
        if col not in df.columns
    ]

    if missing_features:

        st.error(
            "Some model input columns are missing from the dataset: "
            + ", ".join(missing_features)
        )

        return None

    input_data = {}

    with st.form(form_name):

        st.subheader("Enter Tourist Information")

        col1, col2 = st.columns(2)

        for i, feature in enumerate(features):

            series = df[feature].dropna()

            with (col1 if i % 2 == 0 else col2):

                if pd.api.types.is_numeric_dtype(df[feature]):

                    if len(series) == 0:
                        default_value = 0.0
                    else:
                        default_value = float(series.median())

                    input_data[feature] = st.number_input(
                        feature,
                        value=default_value,
                        key=f"{form_name}_{feature}"
                    )

                else:

                    choices = series.astype(str).unique().tolist()

                    if not choices:
                        choices = ["Unknown"]

                    input_data[feature] = st.selectbox(
                        feature,
                        choices,
                        key=f"{form_name}_{feature}"
                    )

        submitted = st.form_submit_button("Predict")

    if submitted:
        return pd.DataFrame([input_data], columns=features)

    return None


# ==========================================
# 9. RATING PREDICTION
# ==========================================

if page == "Rating Prediction":

    st.header("⭐ Tourism Rating Prediction")

    st.write(
        "Predict the expected tourism attraction rating "
        "using the Random Forest Regression Model."
    )

    input_df = create_input(
        rating_model,
        "Rating",
        "rating_form"
    )

    if input_df is not None:

        try:

            prediction = rating_model.predict(input_df)[0]

            st.success(
                f"Predicted Tourism Rating: {prediction:.2f}"
            )

        except Exception as e:

            st.error(f"Prediction Error: {e}")


# ==========================================
# 10. VISIT MODE PREDICTION
# ==========================================

elif page == "Visit Mode Prediction":

    st.header("🧳 Tourist Visit Mode Prediction")

    st.write(
        "Predict the tourist's visit mode using "
        "the Random Forest Classification Model."
    )

    input_df = create_input(
        visit_model,
        "VisitMode",
        "visit_mode_form"
    )

    if input_df is not None:

        try:

            prediction = visit_model.predict(input_df)[0]

            st.success(
                f"Predicted Tourist Visit Mode: {prediction}"
            )

            if hasattr(visit_model, "predict_proba"):

                probabilities = visit_model.predict_proba(input_df)[0]

                classes = visit_model.classes_

                probability_df = pd.DataFrame({
                    "Visit Mode": classes,
                    "Probability (%)": probabilities * 100
                })

                st.subheader("Prediction Probabilities")

                st.dataframe(
                    probability_df,
                    use_container_width=True
                )

        except Exception as e:

            st.error(f"Prediction Error: {e}")
elif page == "Recommendation System":

    st.header("Tourist Attraction Recommendation System")

    st.write(
        "Find the best tourist attractions "
        "based on city and attraction category."
    )

    try:
        df = load_tourism_data()

        cities = sorted(
            df["AttractionCityName"].dropna().astype(str).unique()
        )

        categories = sorted(
            df["AttractionType"].dropna().astype(str).unique()
        )

        selected_city = st.selectbox(
            "Select City",
            ["All Cities"] + cities
        )

        selected_category = st.selectbox(
            "Select Attraction Category",
            ["All Categories"] + categories
        )

        if st.button("Recommend Attractions"):

            city = None if selected_city == "All Cities" else selected_city

            category = (
                None if selected_category == "All Categories"
                else selected_category
            )

            result = recommend_attractions(
                city=city,
                category=category,
                top_n=5
            )

            if not result.empty:

                st.subheader("Top Recommended Attractions")

                st.dataframe(
                    result,
                    use_container_width=True
                )

            else:
                st.warning("No attractions found.")

    except Exception as e:
        st.error(f"Recommendation Error: {e}")


# ==========================================
# 11. MODEL INFORMATION
# ==========================================

elif page == "Model Information":

    st.header("Machine Learning Model Information")

    st.subheader("1. Random Forest Regression")

    st.write("""
    - Algorithm: Random Forest Regressor
    - Task: Predicting tourism attraction ratings
    - Output: Numerical rating prediction
    - Model File: rating_regression.pkl
    """)

    st.divider()

    st.subheader("2. Random Forest Classification")

    st.write("""
    - Algorithm: Random Forest Classifier
    - Task: Predicting tourist visit modes
    - Output: Predicted visit mode category
    - Model File: visit_mode_classifier.pkl
    """)

    st.divider()

    st.subheader("Model Loading Status")

    st.success("Rating Regression Model Loaded Successfully")

    st.success("Visit Mode Classification Model Loaded Successfully")

    st.info(
        "For independent test-set accuracy and other evaluation "
        "metrics, refer to the separate model evaluation results."
    )


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.caption(
    "Tourism Experience Analytics | "
    "Machine Learning Project | Streamlit"
)