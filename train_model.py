import os
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load CSV dataset
data = pd.read_csv(os.path.join(BASE_DIR, "weather_dataset.csv"))

# Features (6 features matching app.py)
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

# Decision Tree model
model = DecisionTreeClassifier(random_state=42)

# Train
model.fit(X_train, y_train)

# Test
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("Model Accuracy:", accuracy)

# Save model
model_path = os.path.join(BASE_DIR, "weather_model.pkl")
joblib.dump(model, model_path)
print("Model saved as weather_model.pkl")