# train_poverty_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import joblib

# Step 1: Create a dummy dataset
data = {
    "income": [5000, 15000, 8000, 20000, 12000, 3000, 25000, 4000, 10000, 18000],
    "family_size": [6, 4, 5, 3, 4, 7, 2, 8, 5, 3],
    "education_years": [5, 12, 8, 15, 10, 4, 16, 3, 9, 14],
    "assets": [1, 3, 2, 4, 3, 0, 5, 1, 2, 4],
    "poverty_status": [0, 1, 0, 1, 1, 0, 1, 0, 0, 1]  # 0 = Below, 1 = Above
}

df = pd.DataFrame(data)

# Step 2: Split features and target
X = df.drop("poverty_status", axis=1)
y = df["poverty_status"]

# Step 3: Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Step 4: Train model
model = LogisticRegression()
model.fit(X_scaled, y)

# Step 5: Save model and scaler
joblib.dump(model, "poverty_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("✅ Model and scaler saved successfully!")