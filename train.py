"""Train the meal-demand model once and save it to model.joblib.

Run:  python train.py babcock_campus_meal_demand.csv
"""
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

FILE = sys.argv[1] if len(sys.argv) > 1 else "babcock_campus_meal_demand.csv"

INPUTS = ["day_of_week", "semester", "academic_phase", "cafeteria_name",
          "registered_students_assigned", "meal_period", "weather_condition",
          "temperature_c"]
TARGET = "total_meals_demanded"

df = pd.read_csv(FILE, parse_dates=["date"])

# 1) Same honesty check as the notebook: train on older days, test on the newest 20%.
cutoff = df.date.sort_values().iloc[int(len(df) * 0.8)]
teach, exam = df[df.date < cutoff], df[df.date >= cutoff]
X_teach = pd.get_dummies(teach[INPUTS])
X_exam = pd.get_dummies(exam[INPUTS]).reindex(columns=X_teach.columns, fill_value=0)
check = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_teach, teach[TARGET])
error = np.abs(check.predict(X_exam) - exam[TARGET].values).mean()
print(f"Test error: {error:.0f} meals on average ({100 * error / exam[TARGET].mean():.1f}%)")

# 2) The model the website uses learns from ALL the records.
X = pd.get_dummies(df[INPUTS])
model = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, df[TARGET])

latest_students = df.sort_values("date").groupby("cafeteria_name")["registered_students_assigned"].last()

joblib.dump({
    "model": model,
    "columns": list(X.columns),
    "students": {k: int(v) for k, v in latest_students.items()},
    "mean_temp": float(df.temperature_c.mean()),
    "sem2_start": df[df.semester == "Second Semester"].date.min().isoformat(),
    "phases": sorted(df.academic_phase.unique()),
    "weathers": sorted(df.weather_condition.unique()),
    "first_date": df.date.min().isoformat(),
    "last_date": df.date.max().isoformat(),
}, "model.joblib")
print("Saved model.joblib")
