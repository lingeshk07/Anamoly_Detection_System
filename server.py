from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

# Load the trained model and label encoders
model = joblib.load('random_forest_model.pkl')
le_dict = joblib.load('label_encoders.pkl')

# Load Field Names to match the input
field_names = pd.read_csv('Field Names.csv', header=None).iloc[:, 0].tolist()

@app.route('/')
def index():
    return "DDoS Attack Simulation - Send POST requests to /predict"

# Route to predict based on input data
@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input data from request
        input_data = request.json.get('input_data', None)
        
        if input_data is None or len(input_data) != len(field_names) - 2:
            return jsonify({'error': 'Invalid input length. Expected {} values.'.format(len(field_names) - 2)}), 400
        
        # Convert input data to DataFrame
        input_df = pd.DataFrame([input_data], columns=field_names[:-2])

        # Encode categorical columns using saved encoders
        for col, le in le_dict.items():
            if col in input_df.columns:
                input_df[col] = le.transform(input_df[col])

        # Make the prediction
        prediction = model.predict(input_df)
        
        # Return prediction result
        return jsonify({'prediction': prediction[0]})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
