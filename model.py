import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

print("Step 1: Load your real data here")
df = pd.read_csv("data.csv")
df.drop(columns=['Unnamed: 0'], inplace=True)

print("Step 2: Separate features and BINARY labels")
X = df.drop(columns=['y'])

# 🔁 Convert multiclass labels to binary: 1 → 1, others → 0
y = df['y'].apply(lambda val: 1 if val == 1 else 0)

print("Step 3: Split data")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

print("Step 4: Train RandomForest binary classifier")
clf = RandomForestClassifier(n_estimators=500, random_state=42)
clf.fit(X_train, y_train)

print("Step 5: Evaluate")
y_pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=["Non-Epilepsy", "Epilepsy"]))

print("Step 6: Save model for daily use")
joblib.dump(clf, "epilepsy_classifier.pkl")
print("Model saved as epilepsy_classifier.pkl")
