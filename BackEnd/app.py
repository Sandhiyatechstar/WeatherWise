from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)   # 🔥 ADD THIS

model = joblib.load("weather_model.pkl")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    features = np.array([[
        data["temperature"],
        data["humidity"],
        data["pressure"],
        data["wind_speed"]
    ]])

    prediction = model.predict(features)[0]

    return jsonify({
        "rain_prediction": "Yes" if prediction == 1 else "No"
    })

if __name__ == "__main__":
    app.run(debug=True)
