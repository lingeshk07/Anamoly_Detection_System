import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

# Step 1: Load the Field Names and Data CSV files
field_names_file = 'Field Names1.csv'
data_file = 'KDDTrain+.csv'

# Load Field Names
field_names = pd.read_csv(field_names_file, header=None)

# Load the KDDTrain+ data and match the columns using Field Names
data = pd.read_csv(data_file, header=None, names=field_names[0].tolist())

# Step 2: Handle categorical columns (convert to numeric)
categorical_columns = ['protocol_type', 'service', 'flag']
data = pd.get_dummies(data, columns=categorical_columns)

# Step 3: Prepare the data for training
X = data.drop(columns=['Target_value', data.columns[-1]])
y = data['Target_value']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Save the feature columns for later use
X_train_columns = X_train.columns.tolist()
with open('X_train_columns.pkl', 'wb') as file:
    pickle.dump(X_train_columns, file)

# Train the model
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Save the trained model
with open('nids_trained_model.pkl', 'wb') as file:
    pickle.dump(clf, file)

print(f"Model and feature columns saved successfully.")


#accuracy - 72.28%
