"""
Train, evaluate and SAVE the models that the Streamlit app loads.

Run (from the repo folder, venv active):
    python scripts/train_model.py

The basic scikit-learn recipe (see the "Getting Started" page of the scikit-learn docs):
1. prepare the data: dropna → get_dummies → train_test_split
2. train:     model.fit(X_train, y_train)
3. evaluate:  model.predict(X_test) → compare with y_test
4. save:      joblib.dump(model, file)          ("Model persistence" in the docs)

The web app never trains. It loads these files and prepares new input the same way.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, mean_absolute_error,
                             r2_score, root_mean_squared_error)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).parent.parent  # works from any folder: paths are relative to this file
MODELS = ROOT / "models"
MODELS.mkdir(parents=True, exist_ok=True)
print("scikit-learn", sklearn.__version__)

# ============================================================== 1. data ====
df = pd.read_csv(ROOT / "data" / "penguins_size.csv", na_values=".")
print(df.shape)
print(df.isna().sum())

# step 1: drop rows with a missing value (na_values="." above: one penguin's sex is ".")
df = df.dropna()
print("after dropna:", df.shape)

# ==================================================== 2. classification ====
print("\n--- Classification: predict the species ---")
CLF_FEATURES = ["island", "culmen_length_mm", "culmen_depth_mm",
                "flipper_length_mm", "body_mass_g", "sex"]

# step 2: text categories → 0/1 columns (island_Biscoe, island_Dream, …, sex_MALE)
X = pd.get_dummies(df[CLF_FEATURES], columns=["island", "sex"], dtype=int)
y = df["species"]
print("columns:", list(X.columns))

# step 3: split. stratify=y keeps the species proportions equal in train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# step 4: train
clf = RandomForestClassifier(random_state=42)
clf.fit(X_train, y_train)

# step 5: evaluate on data the model has never seen
y_pred = clf.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("accuracy:", round(accuracy, 3))
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))   # rows = true species, columns = predicted

# ======================================================== 3. regression ====
print("\n--- Regression: predict body mass (grams) ---")
REG_FEATURES = ["species", "island", "culmen_length_mm", "culmen_depth_mm",
                "flipper_length_mm", "sex"]

Xr = pd.get_dummies(df[REG_FEATURES], columns=["species", "island", "sex"], dtype=int)
yr = df["body_mass_g"]
Xr_train, Xr_test, yr_train, yr_test = train_test_split(
    Xr, yr, test_size=0.2, random_state=42)   # no stratify: the target is a number

reg = LinearRegression()
reg.fit(Xr_train, yr_train)

yr_pred = reg.predict(Xr_test)
mae = mean_absolute_error(yr_test, yr_pred)
rmse = root_mean_squared_error(yr_test, yr_pred)
r2 = r2_score(yr_test, yr_pred)
print(f"MAE = {mae:.0f} g   (on average the prediction is off by about {mae:.0f} g)")
print(f"RMSE = {rmse:.0f} g  (like MAE, but big misses count more)")
print(f"R²  = {r2:.3f}     (share of the variation in mass the model explains)")

# ============================================================== 4. save ====
print("\n--- Save ---")
# step 6: one file per model. A model fitted on a DataFrame remembers its
# column names (model.feature_names_in_), which the app needs.
joblib.dump(clf, MODELS / "penguin_species.joblib")
joblib.dump(reg, MODELS / "penguin_mass.joblib")

info = {"sklearn_version": sklearn.__version__,
        "species_accuracy": round(accuracy, 4),
        "mass_mae": round(mae, 1), "mass_r2": round(r2, 4)}
(MODELS / "model_info.json").write_text(json.dumps(info, indent=2))
for f in sorted(MODELS.iterdir()):
    print(f"{f.name:24s} {f.stat().st_size / 1024:8.1f} KB")

# Prove the file works: the same steps the app will do
model = joblib.load(MODELS / "penguin_species.joblib")
new_penguin = pd.DataFrame([{
    "island": "Biscoe", "culmen_length_mm": 47.5, "culmen_depth_mm": 15.0,
    "flipper_length_mm": 217, "body_mass_g": 5200, "sex": "MALE",
}])
X_new = pd.get_dummies(new_penguin, dtype=int)
X_new = X_new.reindex(columns=model.feature_names_in_, fill_value=0)
print("new penguin →", model.predict(X_new)[0])
