import os
import numpy as np
import pandas as pd
from heart_model import run_heart

rng = np.random.default_rng(42)     # rng(420 mean same random numbers every time
rows = []
N = 1000                            # how many virtual patient

for i in range(N):
    Emax = rng.uniform(0.4, 3.0)    # power of heart
    R = rng.uniform(0.6, 1.4)       # body's obstruction
    Pven = rng.uniform(6, 14)       # flow toward heart
    HR = rng.uniform(55, 100)       # heart rate

    r = run_heart(Emax, R, Pven, HR)

    rows.append({
        "Emax": Emax, "R": R, "Pven": Pven,      # answer (hidden parameters)
        "HR": HR, "EDV": r["EDV"], "EF": r["EF"],  # question (measurable)
        "CO": r["CO"], "BP_sys": r["BP_sys"], "BP_dia": r["BP_dia"],
    })

    if (i + 1) % 100 == 0:
        print(i + 1, "done")

os.makedirs("data", exist_ok=True)
df = pd.DataFrame(rows)
df.to_csv("data/heart_data.csv", index=False)
print(df.head())
print(df.shape)