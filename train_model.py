import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

# 🔥 Load Excel dataset
data = pd.read_excel("weather_dataset.xlsx")

# 🔥 Features (UPDATED)
X = data[[
    "temperature",
    "humidity",
    "pressure",
    "wind_speed",
    "clouds",
    "visibility"
]]

# Target
y = data["rain"]

# Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 🔥 Powerful model
model = RandomForestClassifier(
    n_estimators=150,
    max_depth=10,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Test
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("🔥 Model Accuracy:", accuracy)

# Save model
joblib.dump(model, "weather_model.pkl")
print("✅ Model saved as weather_model.pkl")