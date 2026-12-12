# HOUSE PRICE PREDICTION USING LINEAR REGRESSION

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# -----------------------------------------
# STEP 1: LOAD DATASET
# -----------------------------------------

print("Loading House Price Dataset...")

df = pd.read_csv("kc_house_data.csv")

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

# -----------------------------------------
# STEP 2: DATA CLEANING
# -----------------------------------------

# Remove duplicate records
df.drop_duplicates(inplace=True)

# Remove unnecessary ID column
if "id" in df.columns:
    df.drop(columns=["id"], inplace=True)

# Remove rows without a target price
df.dropna(subset=["price"], inplace=True)

# Remove invalid prices and impossible values
df = df[df["price"] > 0]
df = df[df["bedrooms"] > 0]
df = df[df["sqft_living"] > 0]

print("\nMissing Values:")
print(df.isnull().sum())

# -----------------------------------------
# STEP 3: SELECT FEATURES
# -----------------------------------------

features = [
    "bedrooms",
    "bathrooms",
    "sqft_living",
    "sqft_lot",
    "floors",
    "waterfront",
    "view",
    "condition",
    "grade",
    "sqft_above",
    "sqft_basement",
    "yr_built",
    "yr_renovated",
    "lat",
    "long",
    "sqft_living15",
    "sqft_lot15",
    "zipcode"
]

# Keep only available columns
features = [col for col in features if col in df.columns]

X = df[features].copy()
y = df["price"]

# Convert ZIP code into categorical data
if "zipcode" in X.columns:
    X["zipcode"] = X["zipcode"].astype(str)

# Identify numerical and categorical columns
categorical_features = [
    col for col in ["zipcode"] if col in X.columns
]

numerical_features = [
    col for col in features
    if col not in categorical_features
]

# -----------------------------------------
# STEP 4: DATA PREPROCESSING
# -----------------------------------------

# Handle missing numerical values
numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

# Handle missing categorical values
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])

# -----------------------------------------
# STEP 5: TRAIN TEST SPLIT
# -----------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# -----------------------------------------
# STEP 6: CREATE LINEAR REGRESSION MODEL
# -----------------------------------------

model = Pipeline(steps=[
    ("preprocessing", preprocessor),
    ("regression", LinearRegression())
])

# Train model
print("\nTraining Linear Regression Model...")

model.fit(X_train, y_train)

print("Model Training Completed Successfully!")

# -----------------------------------------
# STEP 7: PREDICTION
# -----------------------------------------

y_pred = model.predict(X_test)

print("\nActual Prices:")
print(y_test.head().values)

print("\nPredicted Prices:")
print(y_pred[:5])

# -----------------------------------------
# STEP 8: MODEL EVALUATION
# -----------------------------------------

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\n----- MODEL PERFORMANCE -----")

print("Mean Absolute Error (MAE):", round(mae, 2))
print("Mean Squared Error (MSE):", round(mse, 2))
print("Root Mean Squared Error (RMSE):", round(rmse, 2))
print("R2 Score:", round(r2, 4))
print("Model Accuracy (R2 %):", round(r2 * 100, 2), "%")

# -----------------------------------------
# STEP 9: ACTUAL VS PREDICTED GRAPH
# -----------------------------------------

plt.figure(figsize=(8, 5))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.xlabel("Actual House Prices")
plt.ylabel("Predicted House Prices")
plt.title("Actual vs Predicted House Prices")
plt.tight_layout()
plt.show()

# -----------------------------------------
# STEP 10: RESIDUAL PLOT
# -----------------------------------------

residuals = y_test - y_pred

plt.figure(figsize=(8, 5))
plt.scatter(y_pred, residuals, alpha=0.5)
plt.axhline(y=0, linestyle="--")
plt.xlabel("Predicted Prices")
plt.ylabel("Residuals")
plt.title("Residual Analysis")
plt.tight_layout()
plt.show()

# -----------------------------------------
# STEP 11: FEATURE IMPORTANCE
# -----------------------------------------

regression_model = model.named_steps["regression"]

feature_names = model.named_steps[
    "preprocessing"
].get_feature_names_out()

coefficients = regression_model.coef_

importance = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

importance["Absolute Value"] = importance["Coefficient"].abs()

importance = importance.sort_values(
    by="Absolute Value",
    ascending=False
)

print("\n----- IMPORTANT FEATURES -----")
print(importance.head(10))

plt.figure(figsize=(10, 6))
top_features = importance.head(10)

sns.barplot(
    data=top_features,
    x="Coefficient",
    y="Feature"
)

plt.title("Top 10 Linear Regression Coefficients")
plt.tight_layout()
plt.show()

# -----------------------------------------
# STEP 12: PREDICT NEW HOUSE PRICE
# -----------------------------------------

# Create sample house details
new_house = pd.DataFrame([{
    "bedrooms": 3,
    "bathrooms": 2,
    "sqft_living": 1800,
    "sqft_lot": 5000,
    "floors": 1,
    "waterfront": 0,
    "view": 0,
    "condition": 3,
    "grade": 7,
    "sqft_above": 1800,
    "sqft_basement": 0,
    "yr_built": 2005,
    "yr_renovated": 0,
    "lat": 47.5,
    "long": -122.2,
    "sqft_living15": 1700,
    "sqft_lot15": 5000,
    "zipcode": "98001"
}])

# Keep only the features used by the model
new_house = new_house[features]

# Predict price
predicted_price = model.predict(new_house)

print("\n----- NEW HOUSE PRICE PREDICTION -----")
print("Number of Bedrooms: 3")
print("Number of Bathrooms: 2")
print("Living Area: 1800 Sqft")

print(
    "Predicted House Price: $",
    round(predicted_price[0], 2)
)

print("\nHouse Price Prediction Completed Successfully!")
