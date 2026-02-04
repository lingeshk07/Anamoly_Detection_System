import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

# Step 1: Load the Field Names
field_names = pd.read_csv('Field Names1.csv', header=None)  # Assuming column names are in a single column
fields = field_names[0].tolist()  # Convert the field names to a list

# Step 2: Load the KDDTrain+ dataset
train_data = pd.read_csv('KDDTrain+.csv', names=fields)  # Using the field names for column headers

# Step 3: Preprocess the training data
# The target column is 'Target_value', which is the second-to-last column
X_train = train_data.drop(columns=['Target_value'])  # Features (all columns except 'Target_value')
y_train = train_data['Target_value']   # Target ('Target_value')

# Convert categorical columns to numerical values using Label Encoding
label_encoders = {}
for column in X_train.select_dtypes(include=['object']).columns:
    label_encoders[column] = LabelEncoder()
    X_train[column] = label_encoders[column].fit_transform(X_train[column])

# Step 4: Train the Gradient Boosting Model (GBM)
gbm_model = GradientBoostingClassifier(n_estimators=100, random_state=42)  # You can adjust n_estimators for performance
gbm_model.fit(X_train, y_train)

# Step 5: Load the KDDTest+ dataset for testing
test_data = pd.read_csv('KDDTest+.csv', names=fields)  # Using the same field names for column headers

# Step 6: Preprocess the test data
X_test = test_data.drop(columns=['Target_value'])  # Features (all columns except 'Target_value')
y_test = test_data['Target_value']   # Target ('Target_value')

# Convert categorical columns to numerical values using Label Encoding
for column in X_test.select_dtypes(include=['object']).columns:
    X_test[column] = label_encoders[column].transform(X_test[column])

# Step 7: Make predictions and evaluate the model
y_pred = gbm_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

# Print the accuracy
print(f'Accuracy of the Gradient Boosting Machine model: {accuracy * 100:.2f}%')


#Accuracy - 71.77%