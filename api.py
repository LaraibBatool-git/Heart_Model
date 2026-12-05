"""Flask server: serves the website and answers /api/twin with your Python model."""
from flask import Flask, jsonify, request, send_from_directory
from twin_input import FEATURES, build_twin

app = Flask(__name__, static_folder=None)

try:  # only needed if the page is opened from a file instead of through this server
    from flask_cors import CORS
    CORS(app)
except ImportError:
    pass


# Warm up the model once so the first browser request is not slow
build_twin({"HR": 75, "EDV": 160, "EF": 30, "CO": 3.7, "BP_sys": 71, "BP_dia": 42})


@app.get("/")
def home():
    return send_from_directory(".", "index.html")


@app.post("/api/twin")
def twin():
    data = request.get_json(silent=True) or {}
    missing = [k for k in FEATURES if k not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400
    try:
        measured = {k: float(data[k]) for k in FEATURES}
    except (TypeError, ValueError):
        return jsonify({"error": "All values must be numbers."}), 400
    if measured["BP_sys"] <= measured["BP_dia"]:
        return jsonify({"error": "Systolic pressure must be higher than diastolic."}), 400
    return jsonify(build_twin(measured))


if __name__ == "__main__":
    print("Open http://127.0.0.1:5000 in your browser")
    import os
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)