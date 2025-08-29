# churn_model.py

# -------------------------------
# Customer Churn Prediction
# -------------------------------

# Step 1: Import libraries
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# Step 2: Load dataset
df = pd.read_csv("Telco-Customer-Churn.csv.csv")
print("✅ Data Loaded Successfully!")
print(df.head())

# Step 3: Data Cleaning
# Convert 'TotalCharges' to numeric (some values may be blank)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
# Fill missing values without using inplace
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

# Step 4: Convert categorical columns to numeric using LabelEncoder
for column in df.columns:
    if df[column].dtype == "object":
        df[column] = LabelEncoder().fit_transform(df[column])

# Step 5: Split features and target
X = df.drop("Churn", axis=1)  # Features
y = df["Churn"]               # Target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 6: Train Random Forest model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Step 7: Evaluate model
y_pred = model.predict(X_test)
print("\n✅ Model Evaluation Results")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Step 8: Save the trained model
joblib.dump(model, "churn_model.pkl")
print("\n✅ Model saved as churn_model.pkl")

# Step 9: Export predictions for Power BI
df_test = X_test.copy()
df_test["Actual_Churn"] = y_test
df_test["Predicted_Churn"] = y_pred
df_test["Churn_Probability"] = model.predict_proba(X_test)[:,1]

# Keep CustomerID if needed for reference
if "customerID" in df.columns:
    df_test["CustomerID"] = df.loc[X_test.index, "customerID"]

df_test.to_csv("predictions.csv", index=False)
print("✅ Predictions saved as predictions.csv")
