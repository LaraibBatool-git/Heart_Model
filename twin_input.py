"""Build a heart digital twin from measurements typed in by the user."""
import joblib
import pandas as pd
from heart_model import run_heart

model = joblib.load("model.pkl")

FEATURES = ["HR", "EDV", "EF", "CO", "BP_sys", "BP_dia"]

# (label, default, min, max) - ranges roughly match the simulated training data
FIELDS = {
    "HR":     ("Heart rate (bpm)",             75,  45, 140),
    "EDV":    ("End-diastolic volume (mL)",   160,  80, 300),
    "EF":     ("Ejection fraction (%)",        30,  15,  75),
    "CO":     ("Cardiac output (L/min)",      3.7, 2.0, 10.0),
    "BP_sys": ("Systolic pressure (mmHg)",     71,  60, 220),
    "BP_dia": ("Diastolic pressure (mmHg)",    42,  35, 140),
}

DRUGS = {
    "No drug":      lambda p: dict(p),
    "Inotrope":     lambda p: {**p, "Emax": p["Emax"] * 1.5},
    "Vasodilator":  lambda p: {**p, "R": p["R"] * 0.78},
    "Diuretic":     lambda p: {**p, "Pven": p["Pven"] - 3},
    "Beta-blocker": lambda p: {**p, "HR": p["HR"] * 0.8},
}


def check_ranges(measured):
    """Return a list of warnings for values outside the training range."""
    warnings = []
    for key, (label, _, lo, hi) in FIELDS.items():
        v = measured[key]
        if not lo <= v <= hi:
            warnings.append(f"{label} = {v} is outside {lo}-{hi}; the estimate may be unreliable.")
    if measured["BP_sys"] <= measured["BP_dia"]:
        warnings.append("Systolic pressure must be higher than diastolic pressure.")
    return warnings


def build_twin(measured):
    """measured: dict with the 6 keys in FEATURES. Returns estimate, twin and drug results."""
    row = pd.DataFrame([{k: float(measured[k]) for k in FEATURES}])
    Emax, R, Pven = model.predict(row[FEATURES])[0]
    est = dict(Emax=float(Emax), R=float(R), Pven=float(Pven), HR=float(measured["HR"]))

    drugs = {}
    for name, change in DRUGS.items():
        r = run_heart(**change(est))
        drugs[name] = {"EF": r["EF"], "CO": r["CO"],
                       "BP_sys": r["BP_sys"], "BP_dia": r["BP_dia"]}
    return {"estimate": est, "warnings": check_ranges(measured), "drugs": drugs}


def ask_user():
    """Ask for each measurement in the terminal; Enter keeps the default."""
    measured = {}
    for key, (label, default, lo, hi) in FIELDS.items():
        while True:
            text = input(f"{label} [{default}]: ").strip()
            try:
                measured[key] = float(text) if text else float(default)
                break
            except ValueError:
                print("Please type a number.")
    return measured


if __name__ == "__main__":
    result = build_twin(ask_user())
    for w in result["warnings"]:
        print("WARNING:", w)
    e = result["estimate"]
    print(f"\nEstimated hidden settings: Emax={e['Emax']:.2f}  R={e['R']:.2f}  Pven={e['Pven']:.1f}\n")
    print(f"{'Drug':14s}{'EF %':>8s}{'CO L/min':>10s}{'BP':>10s}")
    for name, r in result["drugs"].items():
        bp = f"{round(r['BP_sys'])}/{round(r['BP_dia'])}"
        print(f"{name:14s}{r['EF']:8.1f}{r['CO']:10.1f}{bp:>10s}")