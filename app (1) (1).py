from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
import os

app = Flask(__name__)

# Attempt to load the trained model
MODEL_PATH = 'diabetes_model.h5'
try:
    if os.path.exists(MODEL_PATH):
        model = tf.keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully.")
    else:
        model = None
        print("Warning: diabetes_model.h5 not found. Run create_model.py first.")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@app.route('/')
def home():
    """Render the main UI."""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle prediction requests from the frontend."""
    if model is None:
        return jsonify({'error': 'Model not loaded. Please ensure diabetes_model.h5 exists.'}), 500
        
    try:
        data = request.get_json()
        
        # Extract features from the request dictionary
        features = [
            float(data.get('pregnancies', 0)),
            float(data.get('glucose', 0)),
            float(data.get('bloodPressure', 0)),
            float(data.get('skinThickness', 0)),
            float(data.get('insulin', 0)),
            float(data.get('bmi', 0)),
            float(data.get('dpf', 0)),
            float(data.get('age', 0))
        ]
        
        # Convert to numpy array and reshape for prediction
        input_data = np.array([features])
        
        # Make prediction
        prediction = model.predict(input_data, verbose=0)
        
        # The model outputs a probability between 0 and 1
        probability = float(prediction[0][0])
        result = "Diabetic" if probability > 0.5 else "Non-Diabetic"
        
        return jsonify({
            'result': result,
            'probability': probability
        })
        
    except ValueError as ve:
        return jsonify({'error': 'Invalid input data type. Please provide numeric values.'}), 400
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    # Run the application
    app.run(debug=True, host='0.0.0.0', port=5000)
