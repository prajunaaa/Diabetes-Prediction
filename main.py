from src.predict import predict_diabetes

print("=== Diabetes Prediction System ===")

# Example input values
example_input = (6, 148, 72, 35, 0, 33.6, 0.627, 50)
result = predict_diabetes(example_input)

print("Prediction for input data:", result)

# You can also take user input dynamically
user_input = input("Enter 8 feature values separated by commas: ")
user_input = tuple(map(float, user_input.strip().split(",")))
print("Prediction:", predict_diabetes(user_input))
