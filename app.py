import io
import os
import random

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request, send_file

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Load models and test data once at startup
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "epilepsy_binary_classifier_xgb.pkl")
TEST_CSV_PATH = os.path.join(BASE_DIR, "test.csv")

model = joblib.load(MODEL_PATH)

test_df = pd.read_csv(TEST_CSV_PATH)
if "Unnamed: 0" in test_df.columns:
    test_df.drop(columns=["Unnamed: 0"], inplace=True)

# Feature columns are everything except the last column (label)
FEATURE_COLS = test_df.columns[:-1].tolist()
LABEL_COL = test_df.columns[-1]

# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _predict_rows(features_df: pd.DataFrame):
    """Return list of dicts with label, probability for each row."""
    probs = model.predict_proba(features_df)[:, 1]  # P(epilepsy)
    labels = (probs >= 0.5).astype(int)
    results = []
    for i, (label, prob) in enumerate(zip(labels, probs)):
        results.append(
            {
                "index": i,
                "label": int(label),
                "label_name": "Epilepsy" if label == 1 else "Non-Epilepsy",
                "probability": round(float(prob), 4),
            }
        )
    return results


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html", feature_count=len(FEATURE_COLS))


@app.route("/model-info")
def model_info():
    return jsonify(
        {
            "model_type": type(model).__name__,
            "feature_count": len(FEATURE_COLS),
            "test_samples": len(test_df),
            "epilepsy_count": int((test_df[LABEL_COL] == 1).sum()),
            "normal_count": int((test_df[LABEL_COL] != 1).sum()),
        }
    )


@app.route("/sample/<int:index>")
def get_sample(index):
    """Return a specific sample row from test.csv as JSON."""
    if index < 0 or index >= len(test_df):
        return jsonify({"error": f"Index out of range (0–{len(test_df)-1})"}), 400

    row = test_df.iloc[index]
    features = row[FEATURE_COLS].values.tolist()
    true_label = int(row[LABEL_COL])

    return jsonify(
        {
            "index": index,
            "features": features,
            "feature_names": FEATURE_COLS,
            "true_label": true_label,
            "true_label_name": "Epilepsy" if true_label == 1 else "Non-Epilepsy",
        }
    )


@app.route("/sample/random")
def random_sample():
    """Return a random sample row."""
    index = random.randint(0, len(test_df) - 1)
    return get_sample(index)


@app.route("/predict/single", methods=["POST"])
def predict_single():
    """Predict on a single feature vector sent as JSON array."""
    data = request.get_json(force=True)
    features = data.get("features")
    if not features or len(features) != len(FEATURE_COLS):
        return (
            jsonify(
                {
                    "error": f"Expected {len(FEATURE_COLS)} features, got {len(features) if features else 0}"
                }
            ),
            400,
        )

    input_df = pd.DataFrame([features], columns=FEATURE_COLS)
    result = _predict_rows(input_df)[0]
    return jsonify(result)


@app.route("/predict/batch", methods=["POST"])
def predict_batch():
    """Predict on a CSV file. Returns JSON array of predictions."""
    if "file" not in request.files or request.files["file"].filename == "":
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    try:
        df = pd.read_csv(file)
        if "Unnamed: 0" in df.columns:
            df.drop(columns=["Unnamed: 0"], inplace=True)
        # Accept files with or without the label column
        if LABEL_COL in df.columns:
            true_labels = df[LABEL_COL].tolist()
            features_df = df[FEATURE_COLS]
        else:
            true_labels = [None] * len(df)
            features_df = df[FEATURE_COLS]
    except Exception as e:
        return jsonify({"error": str(e)}), 422

    results = _predict_rows(features_df)
    for i, r in enumerate(results):
        tl = true_labels[i]
        r["true_label"] = int(tl) if tl is not None else None
        r["true_label_name"] = (
            ("Epilepsy" if int(tl) == 1 else "Non-Epilepsy") if tl is not None else "Unknown"
        )
    return jsonify({"count": len(results), "predictions": results})


@app.route("/download/sample-csv")
def download_sample_csv():
    """Generate and download a random 20-row sample from test.csv."""
    n = min(20, len(test_df))
    sample = test_df.sample(n=n, random_state=random.randint(0, 9999))
    buf = io.BytesIO()
    sample.to_csv(buf, index=False)
    buf.seek(0)
    return send_file(
        buf,
        mimetype="text/csv",
        as_attachment=True,
        download_name="eeg_sample.csv",
    )


if __name__ == "__main__":
    app.run(
    host="0.0.0.0",
    port=int(os.environ.get("PORT", 8000)),
    debug=False
)