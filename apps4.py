from flask import Flask, request, render_template, redirect, url_for
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
import os
import requests
import mysql.connector
from mysql.connector import Error

app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# MySQL Database Configuration (XAMPP)
DB_HOST = 'localhost'
DB_USER = 'root'
DB_PASSWORD = ''  # Default password for XAMPP
DB_NAME = 'intrusion_detection'

def get_db_connection():
    return mysql.connector.connect(
        host=DB_HOST,
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME
    )

# Variable to store the trained model and label encoders
model = None
target_encoder = None

@app.route('/')
def upload_form():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_and_train():
    global model, target_encoder
    if 'csvFile' not in request.files:
        return 'No file part'
    
    file = request.files['csvFile']
    if file.filename == '':
        return 'No selected file'
    
    if file:
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(file_path)

        data = pd.read_csv(file_path)
        field_names = pd.read_csv('Field Names.csv', header=None).iloc[0].tolist()

        if len(field_names) != len(data.columns):
            return f"Error: The number of columns in the uploaded CSV ({len(data.columns)}) does not match the number of field names in 'Field Names.csv' ({len(field_names)})."

        data.columns = field_names

        X = data.iloc[:, :-2]
        y = data.iloc[:, -2]

        categorical_columns = X.select_dtypes(include=['object']).columns.tolist()

        encoders = {}
        for col in categorical_columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            encoders[col] = le
            joblib.dump(le, f'{col}_encoder.pkl')

        target_encoder = LabelEncoder()
        y = target_encoder.fit_transform(y)
        joblib.dump(target_encoder, 'target_encoder.pkl')

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        joblib.dump(model, 'random_forest_model.pkl')

        return redirect(url_for('take_input'))

@app.route('/takeinput', methods=['GET', 'POST'])
def take_input():
    global target_encoder
    prediction_label = None  

    if request.method == 'POST':
        if model is None:
            return "Model is not trained yet. Please upload a CSV file first."

        input_data = request.form['input_data']
        
        try:
            input_values = input_data.split(',')
            if len(input_values) != 41:
                return "Please provide exactly 41 values for prediction."
        except ValueError:
            return "Invalid input format. Please enter comma-separated values."

        field_names = pd.read_csv('Field Names.csv', header=None).iloc[0].tolist()

        input_values += [0.0, 0.0]

        categorical_columns = ['protocol_type', 'service', 'flag']

        encoders = {}
        for col in categorical_columns:
            try:
                encoders[col] = joblib.load(f'{col}_encoder.pkl')
            except FileNotFoundError:
                return f"Encoder for column {col} not found. Please ensure they were saved during training."

        encoded_input_values = []
        for i, value in enumerate(input_values):
            if field_names[i] in categorical_columns:
                encoded_input_values.append(encoders[field_names[i]].transform([value])[0])
            else:
                encoded_input_values.append(float(value))

        input_df = pd.DataFrame([encoded_input_values], columns=field_names)
        input_df = input_df[field_names[:-2]]

        prediction = model.predict(input_df)

        if target_encoder is None:
            target_encoder = joblib.load('target_encoder.pkl')

        prediction_label = target_encoder.inverse_transform(prediction)[0]

        try:
            requests.post("http://localhost:5001/sendmessage", json={'prediction': prediction_label})
        except Exception as e:
            print(f"Error sending prediction to messagesending.py: {e}")

        # Save the prediction log to the database
        connection = None
        try:
            connection = get_db_connection()
            cursor = connection.cursor()
            sql = "INSERT INTO prediction_logs (input_data, prediction) VALUES (%s, %s)"
            cursor.execute(sql, (input_data, prediction_label))
            connection.commit()
        except Error as e:
            print(f"Error saving log to database: {e}")
        finally:
            if connection is not None and connection.is_connected():
                cursor.close()
                connection.close()

    return render_template('takeinput.html', prediction=prediction_label)

@app.route('/view_log_dashboard')
def view_log_dashboard():
    connection = None
    logs = []
    try:
        connection = get_db_connection()
        cursor = connection.cursor(dictionary=True)
        cursor.execute("SELECT id, input_data, prediction, timestamp FROM prediction_logs ORDER BY timestamp DESC")
        logs = cursor.fetchall()
    except Error as e:
        return f"Error retrieving logs from database: {e}"
    finally:
        if connection is not None and connection.is_connected():
            cursor.close()
            connection.close()
    
    return render_template('view_log_dashboard.html', logs=logs)


@app.route('/attack_info')
def attack_info():
    attack_file_path = os.path.join('static', 'attacks.txt')
    try:
        with open(attack_file_path, 'r') as f:
            content = f.read()
    except FileNotFoundError:
        content = "Error: attacks.txt file not found."

    return render_template('attack_info.html', content=content)


if __name__ == "__main__":
    app.run(debug=True)