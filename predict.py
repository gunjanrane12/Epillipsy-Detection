import pandas as pd
import numpy as np
import joblib

# Load test data
df = pd.read_csv("test.csv")
df.drop(columns=['Unnamed: 0'], inplace=True)

# Load binary classification model
model = joblib.load("epilepsy_binary_classifier_xgb.pkl")

# Feature columns (assumes last column is true label)
feature_columns = df.columns[:-1]

def predict_daily(input_signal):
    """
    Predicts whether the EEG signal is epileptic (1) or not (0).
    input_signal: list or np.array of same length as features
    """
    input_df = pd.DataFrame([input_signal], columns=feature_columns)
    return model.predict(input_df)[0]

print(" # Binary EEG Epilepsy Detection (1 = Epilepsy, 0 = Non-Epilepsy)")
for i in range(15):
    true_class = 1 if df.iloc[i, -1] == 1 else 0  # convert to binary if needed
    sample_signal = df.iloc[i, :-1].values
    predicted_class = predict_daily(sample_signal)

    result_label = "Epilepsy" if predicted_class == 1 else "Non-Epilepsy"
    true_label = "Epilepsy" if true_class == 1 else "Non-Epilepsy"

    print(f"True Class: {true_label}")
    print(f"Predicted Epilepsy Class: {result_label}")
    print()
