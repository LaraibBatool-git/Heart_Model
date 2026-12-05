import joblib
import pandas as pd
from heart_model import run_heart

model = joblib.load("data/model.pkl")
features = ["HR", "EDV", "EF", "CO", "BP_sys", "BP_dia"]

# Hidden "real" patient (heart failure)
true = dict(Emax=0.8, R=0.9, Pven=10, HR=75)
patient = run_heart(**true)

# Build the twin from measurements only
measured = pd.DataFrame([{
    "HR": true["HR"], "EDV": patient["EDV"], "EF": patient["EF"],
    "CO": patient["CO"], "BP_sys": patient["BP_sys"], "BP_dia": patient["BP_dia"],
}])
Emax_h, R_h, Pven_h = model.predict(measured[features])[0]
est = dict(Emax=Emax_h, R=R_h, Pven=Pven_h, HR=true["HR"])

# Each drug is a relative change in one parameter
drugs = {
    "No drug":      lambda p: dict(p),
    "Inotrope":     lambda p: {**p, "Emax": p["Emax"] * 1.5},
    "Vasodilator":  lambda p: {**p, "R": p["R"] * 0.78},
    "Diuretic":     lambda p: {**p, "Pven": p["Pven"] - 3},
    "Beta-blocker": lambda p: {**p, "HR": p["HR"] * 0.8},
}

print(f"{'Drug':14s}{'Patient EF':>12s}{'Twin EF':>10s}{'Patient CO':>12s}{'Twin CO':>10s}")
for name, change in drugs.items():
    real = run_heart(**change(true))
    pred = run_heart(**change(est))
    print(f"{name:14s}{real['EF']:12.1f}{pred['EF']:10.1f}{real['CO']:12.1f}{pred['CO']:10.1f}")