
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

# Load customer dataset
df = pd.read_csv("customer_data.csv")

# Input features
X = df[["Age", "Monthly_Charges", "Tenure", "Support_Calls"]]

# Target variable
y = df["Churn"]

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Create and train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Make predictions
predictions = model.predict(X_test)

# Check accuracy
accuracy = accuracy_score(y_test, predictions)

print("Model trained successfully!")
print("Model accuracy:", accuracy)

# Save trained model
joblib.dump(model, "churn_model.pkl")

print("Model saved successfully!")
