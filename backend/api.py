from flask import Flask, request, jsonify
from flask_cors import CORS
import traceback

from ai.model_trainer import train_model
from ai.model_predicter import predict_on_csv

app = Flask(__name__)
CORS(app)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/train")
def api_train():
    try:
        data = request.get_json(silent=True) or {}
        train_csv = data.get("train_csv", "data/train.csv")
        label_column = data.get("label_column")  # e.g., "collision" if you have it
        threshold_km = float(data.get("threshold_km", 50.0))

        result = train_model(
            train_csv_path=train_csv,
            label_column=label_column,
            threshold_km=threshold_km
        )
        return jsonify({"ok": True, **result})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"ok": False, "error": str(e)}), 400

@app.post("/predict")
def api_predict():
    try:
        data = request.get_json(silent=True) or {}
        test_csv = data.get("test_csv", "data/test.csv")
        label_column = data.get("label_column")  # optional
        threshold_km = float(data.get("threshold_km", 50.0))

        result = predict_on_csv(
            csv_path=test_csv,
            label_column=label_column,
            threshold_km=threshold_km
        )
        return jsonify({"ok": True, **result})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"ok": False, "error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)
