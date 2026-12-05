import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

df = pd.read_csv("data/heart_data.csv")

features = ["HR", "EDV", "EF", "CO", "BP_sys", "BP_dia"]   # measurable data
targets = ["Emax", "R", "Pven"]                              # hidden data

X = df[features]
y = df[targets]

# 70% training data, 30% testing data 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=0)

model = RandomForestRegressor(n_estimators=200, random_state=0)
model.fit(X_train, y_train)

pred = model.predict(X_test)

for i, name in enumerate(targets):
    r2 = r2_score(y_test.iloc[:, i], pred[:, i])
    mae = mean_absolute_error(y_test.iloc[:, i], pred[:, i])
    print(f"{name}: R2 = {r2:.3f}, average error = {mae:.3f}")

joblib.dump(model, "data/model.pkl")      # later use in main app

# Predicted vs real graph
fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for i, name in enumerate(targets):
    axes[i].scatter(y_test.iloc[:, i], pred[:, i], s=8)
    lo, hi = y_test.iloc[:, i].min(), y_test.iloc[:, i].max()
    axes[i].plot([lo, hi], [lo, hi], "r--")
    axes[i].set_xlabel("Asli " + name)
    axes[i].set_ylabel("ML ka andaza")
    axes[i].set_title(name)
plt.tight_layout()
plt.show()