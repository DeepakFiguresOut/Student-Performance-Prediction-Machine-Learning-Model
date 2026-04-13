from flask import Flask, request, render_template
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load model and scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get inputs from form
        hours = float(request.form["hours"])
        scores = float(request.form["scores"])
        extra = request.form["extra"]
        sleep = float(request.form["sleep"])
        questions = float(request.form["questions"])

        # Prepare data
        extra_val = 1 if extra == "Yes" else 0
        data = np.array([[hours, scores, extra_val, sleep, questions]])
        data_scaled = scaler.transform(data)
        prediction = model.predict(data_scaled)[0]

        # Pass both prediction AND original form values back
        return render_template("index.html",
            prediction=round(prediction, 2),
            hours=hours,
            scores=scores,
            extra=extra,
            sleep=sleep,
            questions=questions
        )

    except Exception as e:
        # On error, still try to preserve whatever was submitted
        return render_template("index.html",
            prediction="Error",
            hours=request.form.get("hours", ""),
            scores=request.form.get("scores", ""),
            extra=request.form.get("extra", "No"),
            sleep=request.form.get("sleep", ""),
            questions=request.form.get("questions", "")
        )

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)),debug=True)
