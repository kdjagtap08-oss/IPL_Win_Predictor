import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import pickle

# Load features
data = pd.read_csv("features_ready.csv")

# Split into inputs (X) and output (y)
X = data.drop("team1_won", axis=1)
y = data["team1_won"]

# Split into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training samples :", len(X_train))
print("Testing samples  :", len(X_test))

# Train the model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Test the model
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)

print("\n=== MODEL RESULTS ===")
print(f"Accuracy: {round(accuracy * 100, 2)}%")
print("\nDetailed Report:")
print(classification_report(y_test, predictions))

# Save the model so predict.py can use it later
with open("ipl_model.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model saved to ipl_model.pkl")