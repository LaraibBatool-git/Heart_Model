import joblib
import pandas as pd
from heart_model import run_heart

model = joblib.load("data/model.pkl")
features = ["HR", "EDV", "EF", "CO", "BP_sys", "BP_dia"]

# A "new patient". The twin does not know these hidden values.
true_params = dict(Emax=0.8, R=0.9, Pven=10, HR=75)
patient = run_heart(**true_params)

# What a doctor could measure
measured = pd.DataFrame([{
    "HR": true_params["HR"], "EDV": patient["EDV"], "EF": patient["EF"],
    "CO": patient["CO"], "BP_sys": patient["BP_sys"], "BP_dia": patient["BP_dia"],
}])

# ML estimates the hidden parameters
Emax_hat, R_hat, Pven_hat = model.predict(measured[features])[0]
print("Hidden (true): Emax=0.80  R=0.90  Pven=10.0")
print(f"ML estimate:   Emax={Emax_hat:.2f}  R={R_hat:.2f}  Pven={Pven_hat:.1f}")

# Build the twin from the estimated parameters and compare with the patient
twin = run_heart(Emax_hat, R_hat, Pven_hat, true_params["HR"])
print()
print(f"{'':10s}{'EF%':>8s}{'CO':>8s}{'BP':>10s}")
for name, r in [("Patient", patient), ("Twin", twin)]:
    bp = f"{round(r['BP_sys'])}/{round(r['BP_dia'])}"
    print(f"{name:10s}{r['EF']:8.1f}{r['CO']:8.1f}{bp:>10s}")