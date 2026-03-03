# Smell-ML

Smell-ML is a Flask web application that predicts software code smells using a trained machine learning model.

## Features

- User registration and login (SQLite-backed)
- Code smell prediction with two input modes:
  - `simple`: survey-based inputs or raw code snippet analysis
  - `advanced`: direct numeric feature entry
- Prediction explanation and confidence score (when available)
- Top-N prediction hints from model probabilities
- Prediction history and analytics dashboard

## Tech Stack

- Python 3.10+
- Flask
- scikit-learn
- pandas
- joblib
- SQLite

## Project Structure

- `App/app.py`: Main Flask app
- `App/wsgi.py`: WSGI entrypoint (`application`)
- `App/database.db`: SQLite database
- `App/templates/`: HTML templates
- `App/static/`: Static assets
- `App/model/best_model.joblib`: Trained model bundle
- `requirements.txt`: Python dependencies
- `.env.example`: Environment variable template

## Setup

1. Create and activate a virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies.

```powershell
pip install -r requirements.txt
```

3. Create your environment file.

```powershell
Copy-Item .env.example .env
```

4. (Recommended) Update `SECRET_KEY` in `.env`.

## Running Locally

From the repository root:

```powershell
python App/app.py
```

Default app URL: `http://127.0.0.1:5000`

## Running with Gunicorn (Production-style)

On Linux/macOS (or WSL), from the repo root:

```bash
gunicorn --chdir App wsgi:application --bind 0.0.0.0:5000
```

## Environment Variables

Defined in `.env.example`:

- `SECRET_KEY`: Flask session secret
- `FLASK_DEBUG`: `1` for debug mode, otherwise `0`
- `FLASK_RUN_HOST`: app host (default `0.0.0.0`)
- `FLASK_RUN_PORT`: app port (default `5000`)
- `SESSION_COOKIE_SECURE`: set `1` in HTTPS environments

## Notes

- The app expects model artifacts at `App/model/best_model.joblib`.
- SQLite database is created/updated automatically on startup.
- Prediction labels are mapped to human-readable code smell names in `App/app.py`.

## License

This project is licensed under the terms in [LICENSE](LICENSE).
