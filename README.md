# Heart Digital Twin

A heart-failure digital twin built for an AI lab course. You enter a patient's measurements, a machine-learning model estimates the hidden settings of the heart, and the resulting twin is used to test four drug effects virtually. A 3D heart in the browser beats according to the simulation.

> **Educational demo only.** The patients are simulated and the drug effects are assumptions. This is not medical advice and must not be used for treatment decisions.

## How it works

1. **Physics model.** The left ventricle is modelled with a time-varying elastance and a two-element Windkessel (arteries), with valves acting as one-way diodes. Three hidden settings drive it: contractility `Emax`, vessel resistance `R` and filling pressure `Pven`, plus the heart rate `HR`.
2. **Training data.** 1,000 simulated patients with random hidden settings are run through the model (`make_data.py`). For each one we record what a doctor could measure: HR, end-diastolic volume, ejection fraction, cardiac output and blood pressure.
3. **Inverse model.** A random forest learns to go backwards, from the six measurements to `Emax`, `R` and `Pven` (`train_model.py`). Those estimated settings are the patient's twin.
4. **Virtual drugs.** Each drug is a change to one setting: inotrope (`Emax` x 1.5), vasodilator (`R` x 0.78), diuretic (`Pven` - 3), beta-blocker (`HR` x 0.8). The twin is simulated again and compared with no treatment.

A key finding the demo shows: a drug can raise ejection fraction while lowering cardiac output (for example a beta-blocker), so EF alone is not enough to judge a treatment.

## Project files

| File | Purpose |
|---|---|
| `heart_model.py` | The heart simulation (`run_heart`) |
| `make_data.py` | Generates the 1,000 simulated patients |
| `train_model.py` | Trains the random forest and saves `model.pkl` |
| `twin.py`, `drug_test.py` | Command-line experiments (twin quality, drug tests) |
| `twin_input.py` | Builds a twin from typed-in measurements |
| `api.py` | Flask server: serves the website and the `/api/twin` endpoint |
| `index.html` | The website (3D heart, form, graphs) |
| `model.pkl` | The trained model |
| `requirements.txt` | Python dependencies |

## Run it locally

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
python api.py
```

Open http://127.0.0.1:5000 in your browser. Do not open `index.html` by double-clicking it, because it needs the server.

To retrain the model from scratch:

```bash
python make_data.py
python train_model.py
```

## API

`POST /api/twin` with JSON:

```json
{"HR": 75, "EDV": 160, "EF": 30, "CO": 3.7, "BP_sys": 71, "BP_dia": 42}
```

Returns the estimated settings (`estimate`), range warnings (`warnings`) and the predicted EF, cardiac output and blood pressure for each drug (`drugs`).

## Deploy

On Render: create a Web Service from this repository, build command `pip install -r requirements.txt`, start command `gunicorn api:app --timeout 120`. Set the environment variable `PYTHON_VERSION` to match your local Python.

## Limitations

- All training patients are simulated, so the estimator is only reliable inside the ranges it was trained on. The page warns when an input is outside them.
- The model has only one ventricle and a simple arterial model. It has no valve disease, no rhythm problems and no right heart.
- Blood pressure depends on several hidden settings at once, so vessel resistance is the hardest one to recover.
- Drug effects are fixed multipliers chosen for illustration, not measured doses or responses.
- The beating animation and pressure-volume loops in the browser run a JavaScript port of the same equations; the twin estimate and drug numbers come from the Python model when the server is connected.
