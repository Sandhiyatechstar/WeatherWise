import os
from dotenv import load_dotenv
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import joblib
import numpy as np
import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

app = Flask(__name__)
CORS(app)

model = joblib.load(os.path.join(BASE_DIR, "weather_model.pkl"))

OPENWEATHER_BASE_URL = "https://api.openweathermap.org/data/2.5"
GEMINI_API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    "gemini-3.5-flash-lite:generateContent"
)


def _proxy_openweathermap(endpoint):
    """Forward weather or forecast queries to OpenWeatherMap using server env key."""
    api_key = (
        os.getenv("OPENWEATHERMAP_API_KEY")
        or os.getenv("OPENWEATHER_API_KEY")
        or ""
    ).strip()
    if not api_key:
        return jsonify({"cod": 500, "message": "OPENWEATHERMAP_API_KEY is not configured."}), 500

    params = {
        "appid": api_key,
        "units": request.args.get("units", "metric"),
    }
    city = request.args.get("q", "").strip()
    lat = request.args.get("lat")
    lon = request.args.get("lon")

    if city:
        params["q"] = city
    elif lat is not None and lon is not None:
        params["lat"] = lat
        params["lon"] = lon
    else:
        return jsonify({"cod": 400, "message": "Missing city (q) or coordinates (lat, lon)."}), 400

    try:
        resp = requests.get(f"{OPENWEATHER_BASE_URL}/{endpoint}", params=params, timeout=15)
        return jsonify(resp.json()), resp.status_code
    except requests.RequestException as exc:
        return jsonify({"cod": 502, "message": f"Weather service error: {exc}"}), 502


# Serve frontend
@app.route("/")
def serve_ui():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok"}), 200


@app.route("/api/weather", methods=["GET"])
def get_weather():
    return _proxy_openweathermap("weather")


@app.route("/api/forecast", methods=["GET"])
def get_forecast():
    return _proxy_openweathermap("forecast")


@app.route("/api/gemini", methods=["POST"])
def proxy_gemini():
    """Forward AI insight and chat requests to Gemini using server env key."""
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key:
        return jsonify({"error": {"message": "GEMINI_API_KEY is not configured."}}), 500

    payload = request.get_json(silent=True) or {}
    if "contents" in payload:
        gemini_payload = {"contents": payload["contents"]}
    elif "prompt" in payload:
        gemini_payload = {"contents": [{"parts": [{"text": payload["prompt"]}]}]}
    else:
        return jsonify({"error": {"message": "Missing prompt or contents."}}), 400

    try:
        resp = requests.post(
            GEMINI_API_URL,
            params={"key": api_key},
            json=gemini_payload,
            timeout=30,
        )
        return jsonify(resp.json()), resp.status_code
    except requests.RequestException as exc:
        return jsonify({"error": {"message": f"Gemini service error: {exc}"}}), 502


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}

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
        probability = round(float(prob) * 100, 2)

        return jsonify({
            "rain_probability": probability,
            "prediction": "Rain" if probability > 60 else "No Rain"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    debug = (os.getenv("FLASK_DEBUG") or "false").lower() == "true"
    app.run(host="0.0.0.0", port=port, debug=debug)