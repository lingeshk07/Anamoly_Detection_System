import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib

# Load Field Names.csv (column names, ensure it's row-wise)
field_names = pd.read_csv('Field Names1.csv', header=None).iloc[:, 0].tolist()

# Load KDDTrain+.csv (actual data)
data = pd.read_csv('KDDTrain+.csv', header=None)

# Debugging: Check the number of columns in the data
print(f"Number of columns in KDDTrain+.csv: {data.shape[1]}")
print(f"Number of field names in Field Names.csv: {len(field_names)}")

# Ensure that the number of columns matches between data and field_names
if len(field_names) != data.shape[1]:
    raise ValueError(f"Mismatch: KDDTrain+.csv has {data.shape[1]} columns, but Field Names.csv has {len(field_names)} columns.")

# Set column names to the uploaded CSV (use Field Names.csv)
data.columns = field_names

# Assuming 'Target_value' is the column before the last column
X = data.iloc[:, :-2]
y = data.iloc[:, -2]

# Encode categorical columns
categorical_columns = X.select_dtypes(include=['object']).columns.tolist()
le_dict = {}  # Store label encoders for each categorical column

for col in categorical_columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    le_dict[col] = le

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model and label encoders
joblib.dump(model, 'random_forest_model.pkl')
joblib.dump(le_dict, 'label_encoders.pkl')

print("Model trained and saved.")
