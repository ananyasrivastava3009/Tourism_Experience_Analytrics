import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report,
    confusion_matrix
)

# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "outputs" / "final_tourism_data.csv"

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

# =====================================
# 2. LOAD DATA
# =====================================

df = pd.read_csv(DATA_PATH)

df.columns = df.columns.str.strip()

print("=" * 60)
print("TOURISM MACHINE LEARNING")
print("=" * 60)

print("Dataset Shape:", df.shape)
print("Columns:", df.columns.tolist())

# =====================================
# 3. FIND TARGET COLUMNS
# =====================================

def find_column(options):

    for option in options:
        for col in df.columns:
            if col.lower() == option.lower():
                return col

    return None


rating_col = find_column(["Rating"])

visit_col = find_column([
    "VisitModeName",
    "VisitMode"
])

if rating_col is None:
    raise ValueError("Rating column not found!")

if visit_col is None:
    raise ValueError("Visit Mode column not found!")

# =====================================
# 4. PREPARE FEATURES
# =====================================

def prepare_features(data, target, exclude_rating=False):

    X = data.drop(columns=[target]).copy()

    # Remove target leakage and ID columns
    remove_cols = []

    for col in X.columns:

        name = col.lower()

        if name == "rating" and exclude_rating:
            remove_cols.append(col)

        elif name.endswith("id"):
            remove_cols.append(col)

        elif name in ["transactionid", "userid"]:
            remove_cols.append(col)

        elif X[col].nunique() > 100:
            if X[col].dtype == "object":
                remove_cols.append(col)

    X = X.drop(columns=remove_cols, errors="ignore")

    # Separate numerical and categorical columns
    numeric_cols = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_cols = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    transformers = []

    if numeric_cols:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ])

        transformers.append(
            ("num", numeric_pipeline, numeric_cols)
        )

    if categorical_cols:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy="most_frequent"
            )),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore",
                min_frequency=5
            ))
        ])

        transformers.append(
            ("cat", categorical_pipeline, categorical_cols)
        )

    preprocessor = ColumnTransformer(transformers)

    return X, preprocessor


# =====================================
# 5. REGRESSION MODEL
# =====================================

print("\nSTEP 1: REGRESSION MODEL")

reg_data = df.dropna(subset=[rating_col]).copy()

X_reg, reg_preprocessor = prepare_features(
    reg_data,
    rating_col
)

y_reg = reg_data[rating_col]

X_train, X_test, y_train, y_test = train_test_split(
    X_reg,
    y_reg,
    test_size=0.20,
    random_state=42
)

reg_model = Pipeline([
    ("preprocessor", reg_preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

reg_model.fit(X_train, y_train)

reg_predictions = reg_model.predict(X_test)

mae = mean_absolute_error(y_test, reg_predictions)
rmse = np.sqrt(mean_squared_error(y_test, reg_predictions))
r2 = r2_score(y_test, reg_predictions)

print("\nRegression Results:")
print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))
print("R2 Score:", round(r2, 3))

joblib.dump(
    reg_model,
    MODEL_DIR / "rating_regression.pkl"
)

print("Regression Model Saved!")

# =====================================
# 6. CLASSIFICATION MODEL
# =====================================

print("\nSTEP 2: CLASSIFICATION MODEL")

class_data = df.dropna(subset=[visit_col]).copy()

# Remove very rare classes that cannot be split
class_counts = class_data[visit_col].value_counts()

valid_classes = class_counts[class_counts >= 2].index

class_data = class_data[
    class_data[visit_col].isin(valid_classes)
]

X_class, class_preprocessor = prepare_features(
    class_data,
    visit_col,
    exclude_rating=True
)

y_class = class_data[visit_col]

if y_class.nunique() < 2:
    raise ValueError("Not enough Visit Mode classes!")

X_train, X_test, y_train, y_test = train_test_split(
    X_class,
    y_class,
    test_size=0.20,
    random_state=42,
    stratify=y_class
)

class_model = Pipeline([
    ("preprocessor", class_preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    ))
])

class_model.fit(X_train, y_train)

class_predictions = class_model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    class_predictions
)

print("\nClassification Results:")
print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    class_predictions,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, class_predictions))

joblib.dump(
    class_model,
    MODEL_DIR / "visit_mode_classifier.pkl"
)

print("\nClassification Model Saved!")

# =====================================
# 7. FINAL STATUS
# =====================================

print("\n" + "=" * 60)
print("MACHINE LEARNING TRAINING COMPLETED!")
print("=" * 60)

print("Saved Models:")
print("1. rating_regression.pkl")
print("2. visit_mode_classifier.pkl")