import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

Emin = 0.06
V0 = 10
Rmi = 0.02
Rao = 0.01
C = 1.5
Pven = 10
HR = 75
Emax = 2.5   # healthy heart
R = 0.9

def activation(t):
    T = 60 / HR                 # length of one beat (seconds)
    tn = (t % T) / T            # beat location (0-1)
    if tn < 0.35:               # starting 35%: heart is squeezing
        return np.sin(np.pi * tn / 0.35) ** 2
    return 0.0                  # remaining time

def heart_rhs(t, y):
    V, Pa = y                                   # current situation

    E = Emin + (Emax - Emin) * activation(t)    # Hardness of heart
    Plv = E * (V - V0)                          #pressure of heart(inside)

    Qmi = max(0, (Pven - Plv) / Rmi)            # blood is coming
    Qao = max(0, (Plv - Pa) / Rao)              # blood is escaping

    dV = Qmi - Qao                              # Variation in V
    dPa = (Qao - Pa / R) / C                    # Variation in Pa 
    return [dV, dPa]

beats = 12
T = 60 / HR
t_eval = np.arange(0, beats * T, 0.002)

sol = solve_ivp(heart_rhs, [0, beats * T], [120, 80],
                t_eval=t_eval, max_step=0.002)

t = sol.t
V = sol.y[0]
Pa = sol.y[1]

plt.subplot(2, 1, 1)
plt.plot(t, V)
plt.ylabel("V (mL)")
plt.subplot(2, 1, 2)
plt.plot(t, Pa)
plt.ylabel("Pa (mmHg)")
plt.xlabel("Time (s)")
plt.show()

m = t >= (beats - 1) * T      # sirf aakhri beat
V_last = V[m]
Pa_last = Pa[m]

EDV = V_last.max()            # dil sabse zyada bhara hua
ESV = V_last.min()            # dil sabse zyada khali
SV = EDV - ESV                # ek dhadkan mein nikla hua khoon
EF = 100 * SV / EDV           # ejection fraction (%)
CO = SV * HR / 1000           # cardiac output (litre/minute)

print("EDV:", round(EDV, 1), "mL")
print("ESV:", round(ESV, 1), "mL")
print("SV :", round(SV, 1), "mL")
print("EF :", round(EF, 1), "%")
print("CO :", round(CO, 1), "L/min")
print("BP :", round(Pa_last.max()), "/", round(Pa_last.min()))