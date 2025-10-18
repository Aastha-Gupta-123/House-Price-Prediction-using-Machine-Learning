# predict.py
import pickle
import pandas as pd

# Load model
with open("house_price_model.pkl", "rb") as f:
    saved_data = pickle.load(f)

model = saved_data["model"]
features = saved_data["features"]

print("\n🔹 Please enter house details for price prediction:")

# Collect inputs
input_data = {}
for col in features:
    val = float(input(f"Enter {col} (numeric): "))
    input_data[col] = val

# Convert to DataFrame
X_new = pd.DataFrame([input_data])

# Predict
pred_price = model.predict(X_new)[0]
print(f"\n💰 Predicted House Price: ${pred_price:,.2f}")
