import json
import os
from pathlib import Path

import joblib
import pandas as pd

from flask import (
    Flask,
    jsonify,
    render_template,
    send_file
)

from io import BytesIO

try:
    from .preprocessing import FEATURES
except ImportError:
    from preprocessing import FEATURES


BASE_DIR = Path(__file__).resolve().parent.parent

FRONTEND_DIR = BASE_DIR / "frontend"

MODEL_DIR = BASE_DIR / "models"


app = Flask(
    __name__,
    template_folder=str(FRONTEND_DIR),
    static_folder=str(FRONTEND_DIR)
)


df = pd.read_csv(
    BASE_DIR / "Dataset" / "processed_data.csv"
)


def load_model(filename):

    path = MODEL_DIR / filename

    if path.exists():
        return joblib.load(path)

    return None


soh_model = load_model("soh_model.pkl")

rul_model = load_model("rul_model.pkl")


def battery_status(soh):

    if soh >= 90:
        return "Healthy"

    elif soh >= 80:
        return "Moderate Degradation"

    else:
        return "Below Demo EOL Threshold"


@app.route("/")
def home():

    return render_template("index.html")


@app.route("/api/cells")
def get_cells():

    cells = sorted(
        df["cell"].unique().tolist()
    )

    return jsonify(cells)


@app.route("/api/battery/<cell_id>")
def get_battery(cell_id):

    data = df[
        df["cell"] == cell_id
    ].sort_values("cycle")

    if data.empty:

        return jsonify({
            "error": "Battery not found"
        }), 404

    latest = data.iloc[-1]

    inputs = data.iloc[[-1]][FEATURES]

    current_soh = float(latest["soh"])

    predicted_soh = None

    predicted_rul = None

    if soh_model is not None:

        predicted_soh = round(
            max(
                0,
                float(soh_model.predict(inputs)[0])
            ),
            2
        )

    if current_soh <= 80:

        predicted_rul = 0

    elif rul_model is not None:

        predicted_rul = round(
            max(
                0,
                float(rul_model.predict(inputs)[0])
            )
        )

    result = {
        "cell": cell_id,

        "cycle": int(latest["cycle"]),

        "soh": round(current_soh, 2),

        "predicted_soh": predicted_soh,

        "rul": predicted_rul,

        "temperature": float(
            latest["temperature"]
        ),

        "capacity": round(
            float(latest["discharge_ah"]), 3
        ),

        "voltage": round(
            float(latest["v_max"]), 3
        ),

        "status": battery_status(current_soh),

        "history": {
            "cycles": data["cycle"].tolist(),

            "capacity": data[
                "discharge_ah"
            ].round(4).tolist(),

            "soh": data[
                "soh"
            ].round(2).tolist(),

            "v_max": data["v_max"].tolist(),

            "v_min": data["v_min"].tolist()
        }
    }

    return jsonify(result)


@app.route("/api/metrics")
def get_metrics():

    path = MODEL_DIR / "metrics.json"

    if not path.exists():

        return jsonify({
            "error": "Train the models first"
        }), 404

    with open(path) as file:

        return jsonify(json.load(file))


@app.route("/api/report/<cell_id>")
def download_report(cell_id):

    data = df[df["cell"] == cell_id]

    if data.empty:

        return jsonify({
            "error": "Battery not found"
        }), 404

    output = BytesIO(
        data.to_csv(index=False).encode("utf-8")
    )

    return send_file(
        output,
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"{cell_id}_report.csv"
    )


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "5000")),
        debug=os.environ.get("FLASK_DEBUG", "0") == "1"
    )