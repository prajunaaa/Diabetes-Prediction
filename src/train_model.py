import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import accuracy_score
import pickle

# Make sure models folder exists
os.makedirs("models", exist_ok=True)

# Load dataset (comma-separated, header present)
data = pd.read_csv("data/diabetes.csv")

# Check data
print("Columns:", data.columns)
print(data.head())

# Separate features and target
X = data.drop(columns="Outcome", axis=1)
Y = data["Outcome"]

# Standardize features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train-test split
X_train, X_test, Y_train, Y_test = train_test_split(
    X, Y, test_size=0.2, stratify=Y, random_state=2
)

# Train SVM classifier
classifier = svm.SVC(kernel="linear")
classifier.fit(X_train, Y_train)

# Evaluate
train_acc = accuracy_score(classifier.predict(X_train), Y_train)
test_acc = accuracy_score(classifier.predict(X_test), Y_test)
print(f"Train Accuracy: {train_acc:.2f}")
print(f"Test Accuracy: {test_acc:.2f}")

# Save model and scaler
with open("models/svm_model.pkl", "wb") as f:
    pickle.dump((classifier, scaler), f)

print("Model and scaler saved successfully!")
