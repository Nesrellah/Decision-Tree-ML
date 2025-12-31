from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# Load the trained Decision Tree pipeline
model = joblib.load("model_bundle/decision_tree.joblib")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.form

    # Create input DataFrame (must match training features)
    input_data = pd.DataFrame([{
        "Age": int(data["age"]),
        "Sex": data["sex"],
        "BP": data["bp"],
        "Cholesterol": data["cholesterol"],
        "Na_to_K": float(data["na_to_k"])
    }])

    prediction = model.predict(input_data)[0]

    return render_template(
        "index.html",
        prediction=f"Predicted Drug: {prediction}"
    )

if __name__ == "__main__":
    app.run(debug=True)
