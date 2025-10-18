# train.py
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from xgboost import XGBRegressor
import numpy as np

# Load dataset
df = pd.read_csv("data.csv")

# Candidate features (numeric ones usually available)
candidate_features = [
    'bedrooms','bathrooms','sqft_living','sqft_lot','floors',
    'waterfront','view','condition','grade','sqft_above',
    'sqft_basement','yr_built','yr_renovated',
    'sqft_living15','sqft_lot15'
]

# ✅ Keep only features that actually exist in your CSV
features = [f for f in candidate_features if f in df.columns]

print("✅ Using features:", features)

X = df[features]
y = df['price']

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = XGBRegressor(n_estimators=500, learning_rate=0.05, max_depth=6, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("R² Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

# Save model + feature list
with open("house_price_model.pkl", "wb") as f:
    pickle.dump({"model": model, "features": features}, f)

print("✅ Model trained and saved successfully!")
