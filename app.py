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
        extra = 1 if request.form["extra"] == "Yes" else 0
        sleep = float(request.form["sleep"])
        questions = float(request.form["questions"])

        # Prepare data
        data = np.array([[hours, scores, extra, sleep, questions]])
        data_scaled = scaler.transform(data)

        prediction = model.predict(data_scaled)[0]

        return render_template("index.html", prediction=round(prediction,2))

    except:
        return render_template("index.html", prediction="Error")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 10000)))