import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Step 1: Load the Field Names
field_names = pd.read_csv('Field Names.csv', header=None)  # Assuming column names are in a single column
fields = field_names[0].tolist()  # Convert the field names to a list

# Step 2: Load the KDDTrain+ dataset
train_data = pd.read_csv('KDDTrain+.csv', names=fields)  # Using the field names for column headers

# Step 3: Preprocess the training data
# The target column is 'Target_value', which is the second-to-last column
X_train = train_data.drop(columns=['Target_value'])  # Features (all columns except 'Target_value')
y_train = train_data['Target_value']   # Target ('Target_value')

# Convert categorical columns to numerical values using Label Encoding for features
label_encoders = {}
for column in X_train.select_dtypes(include=['object']).columns:
    label_encoders[column] = LabelEncoder()
    X_train[column] = label_encoders[column].fit_transform(X_train[column])

# Label encoding for the target variable
target_encoder = LabelEncoder()
y_train = target_encoder.fit_transform(y_train)  # Encode the target labels into numeric values

# Step 4: Load the KDDTest+ dataset for testing
test_data = pd.read_csv('KDDTest+.csv', names=fields)  # Using the same field names for column headers

# Step 5: Preprocess the test data
X_test = test_data.drop(columns=['Target_value'])  # Features (all columns except 'Target_value')
y_test = test_data['Target_value']   # Target ('Target_value')

# Convert categorical columns to numerical values using Label Encoding for features
for column in X_test.select_dtypes(include=['object']).columns:
    X_test[column] = label_encoders[column].transform(X_test[column])

# **Fixing the error here: Fit the target encoder on both train and test labels**:
all_labels = pd.concat([y_train, y_test], axis=0)  # Combine both train and test target labels
target_encoder.fit(all_labels)  # Fit the encoder on both train and test labels

# Label encoding for the target variable in the test set
y_test = target_encoder.transform(y_test)  # Encode the test labels into numeric values

# Step 6: Build the KNN Model
k = 5  # Number of neighbors (you can experiment with this value)
knn_model = KNeighborsClassifier(n_neighbors=k)

# Step 7: Train the model
knn_model.fit(X_train, y_train)

# Step 8: Make predictions and evaluate the model
y_pred = knn_model.predict(X_test)

# Calculate the accuracy
accuracy = accuracy_score(y_test, y_pred)

# Print the accuracy
print(f'Accuracy of the KNN model: {accuracy * 100:.2f}%')
