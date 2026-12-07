from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)

model = joblib.load("weather_model.pkl")

# 🔥 SERVE YOUR WEBSITE
@app.route("/")
def serve_ui():
    return send_from_directory(".", "index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    try:
        features = np.array([[
            data["temperature"],
            data["humidity"],
            data["pressure"],
            data["wind_speed"],
            data["clouds"],
            data["visibility"]
        ]])

        prob = model.predict_proba(features)[0][1]
        probability = round(prob * 100, 2)

        return jsonify({
            "rain_probability": probability,
            "prediction": "Rain" if probability > 60 else "No Rain"
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)