
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier

# Load dataset
df = pd.read_csv("titanic.csv")

# Select input features
X = df[["pclass", "sex", "age", "fare"]]

# Select target
y = df["survived"]

# Create ML model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train the model
model.fit(X, y)

# Save trained model
joblib.dump(model, "model.joblib")

print("Model trained successfully!")
print("Model saved as model.joblib")
