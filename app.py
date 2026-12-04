from datetime import date

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

bundle = joblib.load("model.joblib")          # loaded once, not on every request
MODEL = bundle["model"]
COLUMNS = bundle["columns"]
STUDENTS = bundle["students"]                 # latest student count per cafeteria
CAFES = list(STUDENTS)
MEALS = ["Breakfast", "Lunch", "Supper"]
INPUTS = [
    "day_of_week", 
    "semester", 
    "academic_phase", 
    "cafeteria_name",
    "registered_students_assigned", 
    "meal_period", 
    "weather_condition",
    "temperature_c"
]
SAFETY = 1.05                                   # cook 5% extra
DEFAULT_TEMP = round(bundle["mean_temp"], 1)


def make_plan(day, phase, weather, temp, students):
    sem2_start = pd.Timestamp(bundle["sem2_start"])

    semester = "Second Semester" if day >= sem2_start else "First Semester"

    rows = [
        dict(
            day_of_week=day.day_name(),
            semester=semester, 
            academic_phase=phase,
            cafeteria_name=c, 
            registered_students_assigned=students[c], 
            meal_period=m,
            weather_condition=weather, 
            temperature_c=temp)
            for c in CAFES for m in MEALS
    ]

    plan = pd.DataFrame(rows)

    X = pd.get_dummies(plan[INPUTS]).reindex(columns=COLUMNS, fill_value=0)

    plan["expected"] = MODEL.predict(X).round().astype(int)

    plan["cook"] = (np.ceil(plan["expected"] * SAFETY / 10) * 10).astype(int)

    result = {}

    for c, group in plan.groupby("cafeteria_name", sort=False):
        result[c] = {
            "students": students[c],
            "rows": group[["meal_period", "expected", "cook"]].to_dict("records")
        }
    return result


@app.route("/", methods=["GET", "POST"])

def index():
    posted = request.method == "POST"
    form = {
        "date": request.form.get("date", date.today().isoformat()),
        "phase": request.form.get("phase", bundle["phases"][0]),
        "weather": request.form.get("weather", bundle["weathers"][0]),
        "temp": request.form.get("temp", DEFAULT_TEMP),
        "students": [request.form.get(f"students_{i}", STUDENTS[c])for i, c in enumerate(CAFES)]
    }
    plan = error = note = day = None

    if posted:
        try:
            day = pd.Timestamp(form["date"])

        except ValueError:
            error = "Pick a valid date."

        if not error and form["phase"] not in bundle["phases"]:

            error = "Pick an academic phase from the list."

        if not error and form["weather"] not in bundle["weathers"]:

            error = "Pick the weather from the list."

        temp = None
        if not error:
            try:
                temp = float(form["temp"])
                if not 10 <= temp <= 45:
                    raise ValueError
                
            except ValueError:
                error = "Enter a temperature between 10 and 45 °C."

        students = {}
        if not error:
            try:
                for c, value in zip(CAFES, form["students"]):
                    n = int(value)

                    if not 1 <= n <= 100000:
                        raise ValueError
                    students[c] = n

            except ValueError:
                error = "Student numbers must be whole numbers greater than zero."

        if not error:
            plan = make_plan(day, form["phase"], form["weather"], temp, students)
            first, last = pd.Timestamp(bundle["first_date"]), pd.Timestamp(bundle["last_date"])
            if not first <= day <= last + pd.Timedelta(days=60):
                note = (f"The records run from {first:%d %b %Y} to {last:%d %b %Y}. ""Dates far outside that range are less reliable.")

    return render_template("index.html", 
                           form=form, 
                           plan=plan, 
                           error=error, 
                           note=note,
                           day=day, 
                           cafes=CAFES, 
                           phases=bundle["phases"],
                           weathers=bundle["weathers"])


if __name__ == "__main__":
    app.run(debug=True)
