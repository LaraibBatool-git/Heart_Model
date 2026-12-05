import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

# Fixed parameters (Same for every patient)
Emin = 0.06
V0 = 10
Rmi = 0.02
Rao = 0.01
C = 1.5


def activation(t, HR):
    T = 60 / HR
    tn = (t % T) / T
    if tn < 0.35:
        return np.sin(np.pi * tn / 0.35) ** 2
    return 0.0


def heart_rhs(t, y, Emax, R, Pven, HR):
    V, Pa = y
    E = Emin + (Emax - Emin) * activation(t, HR)
    Plv = E * (V - V0)
    Qmi = max(0, (Pven - Plv) / Rmi)
    Qao = max(0, (Plv - Pa) / Rao)
    dV = Qmi - Qao
    dPa = (Qao - Pa / R) / C
    return [dV, dPa]


def run_heart(Emax=2.5, R=0.9, Pven=10, HR=75, beats=12):
    T = 60 / HR
    t_eval = np.arange(0, beats * T, 0.002)
    sol = solve_ivp(heart_rhs, [0, beats * T], [120, 80],
                    t_eval=t_eval, max_step=0.002,
                    args=(Emax, R, Pven, HR))
    t, V, Pa = sol.t, sol.y[0], sol.y[1]

    m = t >= (beats - 1) * T            # onlt last beat
    t, V, Pa = t[m], V[m], Pa[m]
    Plv = np.array([(Emin + (Emax - Emin) * activation(x, HR)) * (v - V0)
                    for x, v in zip(t, V)])

    EDV, ESV = V.max(), V.min()
    SV = EDV - ESV
    return {
        "EDV": EDV, "ESV": ESV, "SV": SV,
        "EF": 100 * SV / EDV,
        "CO": SV * HR / 1000,
        "BP_sys": Pa.max(), "BP_dia": Pa.min(),
        "V": V, "Plv": Plv,
    }


if __name__ == "__main__":
    healthy = run_heart()
    print("Healthy EF:", round(healthy["EF"], 1), "CO:", round(healthy["CO"], 1),
          "BP:", round(healthy["BP_sys"]), "/", round(healthy["BP_dia"]))
    hf = run_heart(Emax=0.8)
    print("HF      EF:", round(hf["EF"], 1), "CO:", round(hf["CO"], 1),
          "BP:", round(hf["BP_sys"]), "/", round(hf["BP_dia"]))
    cases = {
        "HF (no medicine)": dict(Emax=0.8),
        "Inotrope": dict(Emax=1.2),
        "Vasodilator": dict(Emax=0.8, R=0.7),
        "Diuretic": dict(Emax=0.8, Pven=7),
        "Beta-blocker": dict(Emax=0.8, HR=60),
    }
    print()
    print(f"{'Case':22s}{'EF%':>7s}{'CO':>7s}{'BP':>10s}")
    for name, kw in cases.items():
        r = run_heart(**kw)
        bp = f"{round(r['BP_sys'])}/{round(r['BP_dia'])}"
        print(f"{name:22s}{r['EF']:7.1f}{r['CO']:7.1f}{bp:>10s}")
    plt.plot(healthy["V"], healthy["Plv"], label="Healthy")
    plt.plot(hf["V"], hf["Plv"], label="Heart failure")
    plt.xlabel("Volume (mL)")
    plt.ylabel("LV pressure (mmHg)")
    plt.title("PV loop")
    plt.legend()
    plt.show()