from flask import Flask, request, redirect, render_template, url_for
import os
import subprocess

app = Flask(__name__)

# Folder to save uploaded files
UPLOAD_FOLDER = 'uploads'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/')
def upload_form():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'csvFile' not in request.files:
        return 'No file part'
    file = request.files['csvFile']
    if file.filename == '':
        return 'No selected file'
    if file:
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(file_path)
        
        # Call the RandomForestClassifier.py with the uploaded file
        subprocess.run(['python', 'RandomForestClassifier.py', file_path])
        
        return redirect(url_for('takeinput'))
    
if __name__ == "__main__":
    app.run(debug=True)
