import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load the CSV file
file_name = "iris.csv"
data = pd.read_csv(file_name)

# Extract features and labels
X = data.iloc[:, 1:5]  # Features: SepalLengthCm, SepalWidthCm, PetalLengthCm, PetalWidthCm
y = data['Species']    # Target: Species

# Encode labels (converting strings to numerical values)
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.3, random_state=42)

# Train a Random Forest Classifier
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# Predict on the test set
y_pred = clf.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

# Display the results
print("Model Prediction Accuracy:", accuracy)
print("Test Samples Prediction:")
for i, prediction in enumerate(y_pred):
    print(f"Sample {i+1}: Predicted - {label_encoder.inverse_transform([prediction])[0]}, Actual - {label_encoder.inverse_transform([y_test[i]])[0]}")
