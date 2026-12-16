import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# =====================================
# 1. PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "outputs" / "final_tourism_data.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# =====================================
# 2. LOAD DATA AND MODELS
# =====================================

data = pd.read_csv(DATA_PATH)

rating_model = joblib.load(
    MODEL_DIR / "rating_regression.pkl"
)

visit_model = joblib.load(
    MODEL_DIR / "visit_mode_classifier.pkl"
)

print("\n========== MODEL EVALUATION ==========")
print("Dataset loaded:", data.shape)

# =====================================
# 3. RATING REGRESSION
# =====================================

print("\n========== RATING REGRESSION ==========")

target = "Rating"

# Use exactly the input columns expected by the saved pipeline
rating_features = list(rating_model.feature_names_in_)

X = data[rating_features]
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

rating_predictions = rating_model.predict(X_test)

mae = mean_absolute_error(y_test, rating_predictions)
mse = mean_squared_error(y_test, rating_predictions)
rmse = mse ** 0.5
r2 = r2_score(y_test, rating_predictions)

print("MAE:", round(mae, 3))
print("MSE:", round(mse, 3))
print("RMSE:", round(rmse, 3))
print("R2 Score:", round(r2, 3))

# =====================================
# 4. VISIT MODE CLASSIFICATION
# =====================================

print("\n========== VISIT MODE CLASSIFICATION ==========")

target = (
    "VisitModeName"
    if "VisitModeName" in data.columns
    else "VisitMode"
)

visit_features = list(visit_model.feature_names_in_)

X = data[visit_features]
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

visit_predictions = visit_model.predict(X_test)

accuracy = accuracy_score(y_test, visit_predictions)

print("Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    visit_predictions,
    zero_division=0
))

# =====================================
# 5. CONFUSION MATRIX
# =====================================

cm = confusion_matrix(y_test, visit_predictions)

print("\nConfusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm
)

display.plot(cmap="Blues")
plt.title("Visit Mode Confusion Matrix")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png"
)

plt.show()

# =====================================
# 6. FINAL STATUS
# =====================================

print("\n====================================")
print("MODEL EVALUATION COMPLETED!")
print("Confusion Matrix saved in outputs folder.")
print("====================================")