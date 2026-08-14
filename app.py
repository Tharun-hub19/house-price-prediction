from flask import Flask, request, render_template
import pandas as pd
import joblib

app = Flask(__name__)

# model loading
model = joblib.load("House-price-prediction-model.joblib")

features = ["BHK", "Area_SqFt", "Bathrooms", "Balconies", "Property_Age_Yrs"]

# route
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None

    if request.method == "POST":
        try:
            bhk = float(request.form["bhk"])
            area = float(request.form["area"])
            bathroom = float(request.form["bathroom"])
            balcon = float(request.form["balcon"])
            page = float(request.form["page"])

            df_input = pd.DataFrame(
                [[bhk, area, bathroom, balcon, page]],
                columns=features
            )

            prediction = model.predict(df_input)[0]

        except (KeyError, ValueError):
            error = "Please provide valid inputs"

    return render_template("index.html", prediction=prediction, error=error)


if __name__ == "__main__":
    app.run(debug=True, port=5000)