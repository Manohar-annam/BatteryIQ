# BatteryIQ

BatteryIQ is a Flask and machine-learning dashboard for exploring lithium-ion battery degradation. It provides State of Health (SOH) and Remaining Useful Life (RUL) estimates together with battery history charts and downloadable reports.

## Run locally

```powershell
cd C:\Users\annam\Desktop\BatteryIQ
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python backend\app.py
```

Open `http://127.0.0.1:5000`.

## Train models

```powershell
python backend\preprocessing.py
python backend\train_model.py
```

## API

- `GET /api/cells`
- `GET /api/battery/<cell_id>`
- `GET /api/metrics`
- `GET /api/report/<cell_id>`

## Disclaimer

This application is an experimental research prototype. Predictions are not certified battery-safety assessments.
