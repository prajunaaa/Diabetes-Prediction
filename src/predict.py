import numpy as np
import pickle

# Load trained model and scaler
with open("models/svm_model.pkl", "rb") as f:
    classifier, scaler = pickle.load(f)

def predict_diabetes(input_data):
    """
    input_data: tuple or list of 8 features
    Returns: 'Diabetic' or 'Not Diabetic'
    """
    # Convert input to numpy array
    input_array = np.asarray(input_data).reshape(1, -1)

    # Standardize
    std_data = scaler.transform(input_array)

    # Predict
    prediction = classifier.predict(std_data)
    return "Not Diabetic" if prediction[0] == 0 else "Diabetic"

# Example usage
if __name__ == "__main__":
    example_input = (5, 166, 72, 19, 175, 25.8, 0.587, 51)
    result = predict_diabetes(example_input)
    print("Prediction:", result)
