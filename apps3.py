from flask import Flask, request, render_template, redirect, url_for
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
import os
import requests 

app = Flask(__name__)


UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Variable to store the trained model
model = None
target_encoder = None  # Variable to store the target LabelEncoder

@app.route('/')
def upload_form():
    return render_template('index.html')

# Handle file upload and training
@app.route('/upload', methods=['POST'])
def upload_and_train():
    global model, target_encoder
    if 'csvFile' not in request.files:
        return 'No file part'
    
    file = request.files['csvFile']
    if file.filename == '':
        return 'No selected file'
    
    if file:
        # Save the uploaded CSV file
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(file_path)

        # Load the uploaded CSV file
        data = pd.read_csv(file_path)

        # Load the field names from 'Field Names.csv' (single row, column names)
        field_names = pd.read_csv('Field Names.csv', header=None).iloc[0].tolist()

        # Debugging: Check the number of columns in both CSVs
        print("Number of columns in uploaded CSV:", len(data.columns))
        print("Number of columns in Field Names.csv:", len(field_names))

        # Ensure that the number of columns match
        if len(field_names) != len(data.columns):
            return f"Error: The number of columns in the uploaded CSV ({len(data.columns)}) does not match the number of field names in 'Field Names.csv' ({len(field_names)})."

        # Set field names to the uploaded CSV (column names from Field Names.csv)
        data.columns = field_names

        # Assuming 'Target_value' is the column before the last column
        X = data.iloc[:, :-2]  # Features (all columns except the last two)
        y = data.iloc[:, -2]   # Target column (Target_value)

        # Handle categorical columns: Convert them into numerical format
        categorical_columns = X.select_dtypes(include=['object']).columns.tolist()

        # Apply LabelEncoder or OneHotEncoder to the categorical columns
        encoders = {}
        for col in categorical_columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            # Save the encoder for each categorical column
            encoders[col] = le
            joblib.dump(le, f'{col}_encoder.pkl')

        # Encoding the target variable (Target_value)
        target_encoder = LabelEncoder()
        y = target_encoder.fit_transform(y)
        # Save the LabelEncoder for the target column
        joblib.dump(target_encoder, 'target_encoder.pkl')

        # Split the dataset into train and test sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train the Random Forest Classifier
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Save the trained model
        joblib.dump(model, 'random_forest_model.pkl')

        # Redirect to the input form for prediction after training
        return redirect(url_for('take_input'))  # Correctly referencing the function name

# Page to take input for prediction
@app.route('/takeinput', methods=['GET', 'POST'])
def take_input():
    global target_encoder
    prediction_label = None  

    if request.method == 'POST':
        if model is None:
            return "Model is not trained yet. Please upload a CSV file first."

        # Get input data from form (41 values will be provided)
        input_data = request.form['input_data']
        
        # Convert input data (string) to a list of values
        try:
            input_values = input_data.split(',')
            if len(input_values) != 41:
                return "Please provide exactly 41 values for prediction."
        except ValueError:
            return "Invalid input format. Please enter comma-separated values."

        # Load the column names from 'Field Names.csv' (it has 43 values)
        field_names = pd.read_csv('Field Names.csv', header=None).iloc[0].tolist()

        # Add missing two columns (with default values, for example, 0.0)
        input_values += [0.0, 0.0]  # Adding the last two columns with default values

        # We need to convert categorical values to numerical values using the same encoding used in training
        categorical_columns = ['protocol_type', 'service', 'flag']  # Update this with the actual categorical columns in your data

        # Load label encoders for categorical columns (this should have been saved during training)
        encoders = {}
        for col in categorical_columns:
            try:
                # Assuming you saved encoders as joblib files during training
                encoders[col] = joblib.load(f'{col}_encoder.pkl')
            except FileNotFoundError:
                return f"Encoder for column {col} not found. Please ensure they were saved during training."

        # Encode categorical values using the loaded encoders
        encoded_input_values = []
        for i, value in enumerate(input_values):
            if field_names[i] in categorical_columns:
                # Use the corresponding label encoder for this column
                encoded_input_values.append(encoders[field_names[i]].transform([value])[0])
            else:
                # For numerical columns, just append the value
                encoded_input_values.append(float(value))  # Ensure the values are floats

        # Create a DataFrame with the encoded input values and column names
        input_df = pd.DataFrame([encoded_input_values], columns=field_names)

        # Reorder the input DataFrame to match the model's expected feature order
        input_df = input_df[field_names[:-2]]  # Exclude the last two columns including 'Target_value'

        # Make the prediction using the trained model
        prediction = model.predict(input_df)

        # Load the saved LabelEncoder for the target column (if not loaded already)
        if target_encoder is None:
            target_encoder = joblib.load('target_encoder.pkl')

        # Decode the prediction to get the original label (e.g., "normal" or "intensive")
        prediction_label = target_encoder.inverse_transform(prediction)[0]

        # Send the prediction to messagesending.py
        try:
            requests.post("http://localhost:5001/sendmessage", json={'prediction': prediction_label})
        except Exception as e:
            print(f"Error sending prediction to messagesending.py: {e}")

    return render_template('takeinput.html', prediction=prediction_label)


if __name__ == "__main__":
    app.run(debug=True)
