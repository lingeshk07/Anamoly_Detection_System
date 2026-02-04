from flask import Flask, request, render_template, redirect, url_for
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
import os

app = Flask(__name__)

# Path to the folder where files are uploaded
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Variable to store the trained model
model = None

@app.route('/')
def upload_form():
    return render_template('index.html')

# Handle file upload and training
@app.route('/upload', methods=['POST'])
def upload_and_train():
    global model
    if 'csvFile' not in request.files:
        return 'No file part'
    
    file = request.files['csvFile']
    if file.filename == '':
        return 'No selected file'
    
    if file:
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(file_path)

        # Load the uploaded CSV file
        data = pd.read_csv(file_path)

        # Load the field names from 'Field Names.csv'
        field_names = pd.read_csv('Field Names.csv').columns.tolist()

        # Set field names to the uploaded CSV
        data.columns = field_names

        # Assume the second to last column is the target (from your previous description)
        X = data.iloc[:, :-2]  # Features
        y = data.iloc[:, -2]   # Target column

        # Encoding the target variable if needed (in case of categorical labels)
        le = LabelEncoder()
        y = le.fit_transform(y)

        # Split the dataset into train and test sets
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Train the Random Forest Classifier
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Save the trained model
        joblib.dump(model, 'random_forest_model.pkl')

        return redirect(url_for('take_input'))

# Page to take input for prediction
@app.route('/takeinput')
def take_input():
    return render_template('takeinput.html')

# Handle the prediction request
@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return "Model is not trained yet. Please upload a CSV file first."

    # Get input data from form
    input_data = request.form['input_data']
    
    # Convert input data (string) to a list of values
    input_values = [float(x) for x in input_data.split(',')]

    # Convert input into DataFrame with a single row (matching the model's feature structure)
    input_df = pd.DataFrame([input_values])

    # Make the prediction
    prediction = model.predict(input_df)

    return f'The predicted output is: {prediction[0]}'

if __name__ == "__main__":
    app.run(debug=True)
