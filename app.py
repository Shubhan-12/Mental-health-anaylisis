from flask import Flask, request, jsonify
from flask_cors import CORS

import joblib
import numpy as np

app = Flask(__name__)

CORS(app)

# Load ML model
model = joblib.load(r"./mental_health_model.pkl")

# Load scaler
scaler = joblib.load(r"./scaler.pkl")

# Home route
@app.route('/')
def home():
    return "Mental Health Analyzer API Running"

# Prediction route
@app.route('/predict', methods=['POST'])
def predict():

    data = request.json

    sleep_hours = float(data['sleep_hours'])
    stress_level = float(data['stress_level'])
    work_pressure = float(data['work_pressure'])
    social_activity = float(data['social_activity'])
    exercise_hours = float(data['exercise_hours'])
    screen_time = float(data['screen_time'])

    features = np.array([[
        sleep_hours,
        stress_level,
        work_pressure,
        social_activity,
        exercise_hours,
        screen_time
    ]])

    # Scale input
    scaled_features = scaler.transform(features)

    # Predict
    prediction = model.predict(scaled_features)

    return jsonify({
        "prediction": prediction[0]
    })

if __name__ == '__main__':
    app.run(debug=True)