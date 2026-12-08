import joblib
import os

# Load your original model
model = joblib.load("models/customer_churn_model.pkl")

# Save a compressed version
joblib.dump(
    model,
    "models/customer_churn_model_compressed.pkl",
    compress=3
)

# Check the new file size
size = os.path.getsize(
    "models/customer_churn_model_compressed.pkl"
) / (1024 * 1024)

print(f"Compressed model size: {size:.2f} MB")