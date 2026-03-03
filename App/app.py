import os
import sqlite3
from flask import Flask, render_template, request, redirect, url_for, flash, session
from werkzeug.security import generate_password_hash, check_password_hash
import joblib
import pandas as pd
import json
import re

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "best_model.joblib")
print(f"Loading model from: {MODEL_PATH}")
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
target_col = bundle["target_column"]
binary_top_class = bundle.get("binary_top_class")

CODE_SMELL_MAP = {
    0:  "Brain Class",
    1:  "Brain Method",
    2:  "Class Change Proneness",
    3:  "Class Data Should be Private",
    4:  "Complex Class",
    5:  "Data Class",
    6:  "Data Clump",
    7:  "Dead Code",
    8:  "Divergent Change",
    9:  "Duplicate Code",
    10: "Feature Envy",
    11: "God Class",
    12: "Inappropriate Intimacy",
    13: "Large Class",
    14: "Lazy Class",
    15: "Long Method",
    16: "Long Parameter List",
    17: "Middle Man",
    18: "Parallel Inheritance",
    19: "Primitive Obsession",
    20: "Refused Bequest",
    21: "Shotgun Surgery",
    22: "Spaghetti Code",
    23: "Speculative Generality",
    24: "Swiss Army Knife",
    25: "Switch Statement"
}

ADVANCED_DEFAULTS = {
    "Min": 0.951,
    "Median": 0.96,
    "Mean": 0.958,
    "SD": 0.964,
    "Max": 0.964,
    "Machine Learning Algorithm_labeled": 12,
    "Evaluation Metric_labeled": 2
}

# Heuristic mapping so non-technical users can provide simple project context.
SIMPLE_OPTION_SCORES = {
    "project_size": {"small": 0.25, "medium": 0.55, "large": 0.85},
    "change_frequency": {"low": 0.25, "medium": 0.55, "high": 0.85},
    "inheritance_usage": {"low": 0.20, "medium": 0.55, "high": 0.85},
    "encapsulation_discipline": {"weak": 0.85, "moderate": 0.55, "strong": 0.25},
    "team_coupling": {"low": 0.25, "medium": 0.55, "high": 0.85},
}

SMELL_EXPLANATIONS = {
    "Middle Man": "This class mostly forwards work to other classes. Consider moving behavior closer to the real owner.",
    "Class Data Should be Private": "Data exposure is too broad. Restrict field visibility and use controlled access methods.",
    "Inappropriate Intimacy": "Classes are too dependent on each other internals. Reduce tight coupling through cleaner interfaces.",
    "Refused Bequest": "A subclass inherits behavior it does not use. Revisit inheritance and prefer composition when suitable.",
    "Speculative Generality": "There is unused or over-generalized design. Remove abstractions that are not solving active needs.",
    "God Class": "Too much responsibility in one class. Split by cohesive responsibilities.",
    "Long Method": "Method is doing too many things. Extract smaller, focused methods.",
    "Feature Envy": "Method depends heavily on another class data. Move behavior nearer to that data.",
    "Data Class": "Class has data but little behavior. Add domain behavior or simplify structure.",
}

RARE_SMELLS = {
    "Middle Man",
    "Class Data Should be Private",
    "Inappropriate Intimacy",
    "Refused Bequest",
    "Speculative Generality",
}

top_class_name = CODE_SMELL_MAP.get(binary_top_class, f"Label {binary_top_class}") if binary_top_class is not None else None
negative_class_name = f"Not {top_class_name}" if top_class_name else "Negative Class"
CODE_SMELL_MAP[-1] = negative_class_name


def decode_prediction(raw_prediction):
    raw_prediction = int(raw_prediction)
    classes = set(getattr(model, "classes_", []))

    # Current saved model is binary (0/1); decode 1 as the configured top smell.
    if classes == {0, 1} and binary_top_class is not None:
        if raw_prediction == 1:
            resolved_label = int(binary_top_class)
            return resolved_label, CODE_SMELL_MAP.get(resolved_label, f"Label {resolved_label}")
        return -1, negative_class_name

    return raw_prediction, CODE_SMELL_MAP.get(raw_prediction, f"Label {raw_prediction}")

def get_smell_explanation(smell_name):
    return SMELL_EXPLANATIONS.get(
        smell_name,
        "Potential maintainability risk detected. Review class responsibilities, coupling, and abstraction usage."
    )

def calculate_confidence(input_df):
    if not hasattr(model, "predict_proba"):
        return None
    try:
        probabilities = model.predict_proba(input_df)[0]
        return float(max(probabilities))
    except Exception:
        return None

def get_top_predictions(input_df, limit=3):
    if not hasattr(model, "predict_proba"):
        return []
    try:
        proba = model.predict_proba(input_df)[0]
        classes = list(getattr(model, "classes_", []))
        ranked = sorted(
            zip(classes, proba),
            key=lambda item: item[1],
            reverse=True
        )[:limit]
        results = []
        for label, score in ranked:
            label = int(label)
            smell_name = CODE_SMELL_MAP.get(label, f"Label {label}")
            results.append({
                "label": label,
                "name": smell_name,
                "score": float(score),
                "is_rare_focus": smell_name in RARE_SMELLS
            })
        return results
    except Exception:
        return []

def _clamp01(value):
    return max(0.0, min(1.0, float(value)))

def extract_features_from_code(code_text):
    text = code_text or ""
    raw_lines = [line.rstrip() for line in text.splitlines()]
    non_empty_lines = [line for line in raw_lines if line.strip()]
    code_lines = [
        line for line in non_empty_lines
        if not line.strip().startswith(("//", "/*", "*", "#"))
    ]

    loc = max(len(code_lines), 1)
    method_pattern = r"\b(public|private|protected)?\s*(static\s+)?[\w<>\[\]]+\s+\w+\s*\([^;]*\)\s*\{|^\s*def\s+\w+\s*\("
    method_count = len(re.findall(method_pattern, text, re.MULTILINE))
    public_field_count = len(re.findall(r"\bpublic\s+[\w<>\[\]]+\s+\w+\s*(=|;)", text))
    private_field_count = len(re.findall(r"\bprivate\s+[\w<>\[\]]+\s+\w+\s*(=|;)", text))
    delegation_count = len(re.findall(r"\breturn\s+\w+(\.\w+)+\s*\(", text))
    import_count = len(re.findall(r"^\s*(import|from)\s+", text, re.MULTILINE))
    inheritance_count = len(re.findall(r"\b(extends|implements)\b", text))
    abstract_count = len(re.findall(r"\b(abstract|interface)\b", text))
    complexity_count = len(re.findall(r"\b(if|for|while|switch|catch|case)\b|&&|\|\|", text))
    todo_count = len(re.findall(r"\b(TODO|FIXME|HACK)\b", text))
    external_call_count = len(re.findall(r"\w+\.\w+\(", text))

    size_score = _clamp01(loc / 320)
    avg_method_len = loc / max(method_count, 1)
    method_size_score = _clamp01(avg_method_len / 45)
    encapsulation_risk = _clamp01(public_field_count / max(public_field_count + private_field_count, 1))
    delegation_risk = _clamp01(delegation_count / max(method_count, 1))
    coupling_risk = _clamp01((import_count + external_call_count / 8) / 30)
    inheritance_risk = _clamp01((inheritance_count + abstract_count) / 6)
    complexity_risk = _clamp01((complexity_count + todo_count * 2) / max(loc / 3, 1))

    risk_scores = [
        size_score,
        method_size_score,
        encapsulation_risk,
        delegation_risk,
        coupling_risk,
        inheritance_risk,
        complexity_risk,
    ]
    risk_scores_sorted = sorted(risk_scores)
    mean_score = sum(risk_scores) / len(risk_scores)
    variance = sum((value - mean_score) ** 2 for value in risk_scores) / len(risk_scores)
    median_score = risk_scores_sorted[len(risk_scores_sorted) // 2]

    return {
        "Min": round(risk_scores_sorted[0], 3),
        "Median": round(median_score, 3),
        "Mean": round(mean_score, 3),
        "SD": round(variance ** 0.5, 3),
        "Max": round(risk_scores_sorted[-1], 3),
        "Machine Learning Algorithm_labeled": ADVANCED_DEFAULTS["Machine Learning Algorithm_labeled"],
        "Evaluation Metric_labeled": ADVANCED_DEFAULTS["Evaluation Metric_labeled"],
        "__code_summary__": {
            "loc": loc,
            "method_count": method_count,
            "public_field_count": public_field_count,
            "private_field_count": private_field_count,
            "complexity_signals": complexity_count,
        },
    }

def build_advanced_input(form):
    return {
        "Min": float(form.get('Min', ADVANCED_DEFAULTS["Min"])),
        "Median": float(form.get('Median', ADVANCED_DEFAULTS["Median"])),
        "Mean": float(form.get('Mean', ADVANCED_DEFAULTS["Mean"])),
        "SD": float(form.get('SD', ADVANCED_DEFAULTS["SD"])),
        "Max": float(form.get('Max', ADVANCED_DEFAULTS["Max"])),
        "Machine Learning Algorithm_labeled": int(form.get('Machine Learning Algorithm_labeled', ADVANCED_DEFAULTS["Machine Learning Algorithm_labeled"])),
        "Evaluation Metric_labeled": int(form.get('Evaluation Metric_labeled', ADVANCED_DEFAULTS["Evaluation Metric_labeled"]))
    }

def build_simple_input(form):
    code_text = (form.get("code_text") or "").strip()
    code_language = form.get("code_language", "java")

    if code_text:
        code_input = extract_features_from_code(code_text)
        code_input["__simple_profile__"] = {
            "mode": "code",
            "code_language": code_language,
            "code_characters": len(code_text),
        }
        return code_input

    project_size = form.get("project_size", "medium")
    change_frequency = form.get("change_frequency", "medium")
    inheritance_usage = form.get("inheritance_usage", "medium")
    encapsulation_discipline = form.get("encapsulation_discipline", "moderate")
    team_coupling = form.get("team_coupling", "medium")

    size_score = SIMPLE_OPTION_SCORES["project_size"].get(project_size, 0.55)
    change_score = SIMPLE_OPTION_SCORES["change_frequency"].get(change_frequency, 0.55)
    inheritance_score = SIMPLE_OPTION_SCORES["inheritance_usage"].get(inheritance_usage, 0.55)
    encapsulation_score = SIMPLE_OPTION_SCORES["encapsulation_discipline"].get(encapsulation_discipline, 0.55)
    coupling_score = SIMPLE_OPTION_SCORES["team_coupling"].get(team_coupling, 0.55)

    scores = [size_score, change_score, inheritance_score, encapsulation_score, coupling_score]
    computed_min = min(scores)
    computed_max = max(scores)
    computed_mean = sum(scores) / len(scores)
    variance = sum((value - computed_mean) ** 2 for value in scores) / len(scores)
    computed_sd = variance ** 0.5
    computed_median = sorted(scores)[len(scores) // 2]

    return {
        "Min": round(computed_min, 3),
        "Median": round(computed_median, 3),
        "Mean": round(computed_mean, 3),
        "SD": round(computed_sd, 3),
        "Max": round(computed_max, 3),
        "Machine Learning Algorithm_labeled": ADVANCED_DEFAULTS["Machine Learning Algorithm_labeled"],
        "Evaluation Metric_labeled": ADVANCED_DEFAULTS["Evaluation Metric_labeled"],
        "__simple_profile__": {
            "mode": "survey",
            "project_size": project_size,
            "change_frequency": change_frequency,
            "inheritance_usage": inheritance_usage,
            "encapsulation_discipline": encapsulation_discipline,
            "team_coupling": team_coupling
        }
    }

def parse_json_safe(value):
    if isinstance(value, (dict, list)):
        return value
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value

app = Flask(__name__)
app.secret_key = os.getenv("SECRET_KEY", "dev-only-change-me")
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.getenv("SESSION_COOKIE_SECURE", "0") == "1"

DATABASE = os.path.join(BASE_DIR, "database.db")
LEGACY_DATABASE = os.path.join(os.path.dirname(BASE_DIR), "database.db")

def get_db_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def get_legacy_db_connection():
    if not os.path.exists(LEGACY_DATABASE):
        return None
    conn = sqlite3.connect(LEGACY_DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def migrate_user_to_primary(user_row):
    if not user_row:
        return
    conn = get_db_connection()
    c = conn.cursor()
    c.execute(
        '''
        INSERT OR IGNORE INTO users (username, email, phone_number, password)
        VALUES (?, ?, ?, ?)
        ''',
        (user_row["username"], user_row["email"], user_row["phone_number"], user_row["password"])
    )
    conn.commit()
    conn.close()

def init_db():
    conn = get_db_connection()
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL UNIQUE,
            email TEXT NOT NULL UNIQUE,
            phone_number TEXT NOT NULL,
            password TEXT NOT NULL
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            input_data TEXT NOT NULL,
            prediction_label INTEGER NOT NULL,
            prediction_name TEXT NOT NULL,
            prediction_mode TEXT DEFAULT 'advanced',
            explanation_summary TEXT DEFAULT '',
            confidence REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Lightweight migration for older databases.
    existing_columns = [row[1] for row in c.execute("PRAGMA table_info(predictions)").fetchall()]
    if "prediction_mode" not in existing_columns:
        c.execute("ALTER TABLE predictions ADD COLUMN prediction_mode TEXT DEFAULT 'advanced'")
    if "explanation_summary" not in existing_columns:
        c.execute("ALTER TABLE predictions ADD COLUMN explanation_summary TEXT DEFAULT ''")
    if "confidence" not in existing_columns:
        c.execute("ALTER TABLE predictions ADD COLUMN confidence REAL")

    conn.commit()
    conn.close()

init_db()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        conn.close()

        if not user:
            legacy_conn = get_legacy_db_connection()
            if legacy_conn is not None:
                user = legacy_conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
                legacy_conn.close()
                migrate_user_to_primary(user)

        if user and check_password_hash(user['password'], password):
            session['username'] = user['username']
            flash('Login successful!', 'success')
            return redirect(url_for('home'))
        else:
            flash('Invalid username or password.', 'error')

    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        phone_number = request.form['phone_number']
        password = request.form['password']
        confirm_password = request.form['confirm_password']

        if password != confirm_password:
            flash('Passwords do not match.', 'error')
            return render_template('register.html')

        conn = get_db_connection()
        user_check = conn.execute(
            'SELECT * FROM users WHERE username = ? OR email = ?',
            (username, email)
        ).fetchone()

        if user_check:
            flash('Username or email already exists. Please choose a different one.', 'error')
            conn.close()
            return render_template('register.html')
        hashed_password = generate_password_hash(password)

        try:
            conn.execute(
                'INSERT INTO users (username, email, phone_number, password) VALUES (?, ?, ?, ?)',
                (username, email, phone_number, hashed_password)
            )
            conn.commit()
            flash('Registration successful! You can now log in.', 'success')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('An error occurred during registration. Please try again.', 'error')
        finally:
            conn.close()

    return render_template('register.html')

@app.route('/logout')
def logout():
    session.pop('username', None)
    flash('You have been logged out.', 'info')
    return redirect(url_for('home'))

@app.route('/home')
def home():
    if 'username' not in session:
        flash('Please log in to access the home page.', 'error')
        return redirect(url_for('login'))

    conn = get_db_connection()
    user = conn.execute(
        'SELECT username, email, phone_number FROM users WHERE username = ?',
        (session['username'],)
    ).fetchone()
    conn.close()

    return render_template('home.html', user=user)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        if 'username' not in session:
            flash('You must be logged in to make predictions.', 'error')
            return redirect(url_for('login'))

        try:
            input_mode = request.form.get("input_mode", "advanced")
            custom_input = build_simple_input(request.form) if input_mode == "simple" else build_advanced_input(request.form)
            model_input = {k: v for k, v in custom_input.items() if not k.startswith("__")}

            input_df = pd.DataFrame([model_input])
            raw_prediction = int(model.predict(input_df)[0])
            prediction_label, prediction_name = decode_prediction(raw_prediction)
            confidence = calculate_confidence(input_df)
            top_predictions = get_top_predictions(input_df, limit=3)
            explanation_summary = get_smell_explanation(prediction_name)

            conn = get_db_connection()
            c = conn.cursor()
            c.execute('''
                INSERT INTO predictions (
                    username, input_data, prediction_label, prediction_name, prediction_mode, explanation_summary, confidence
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
            ''', (
                session['username'],
                json.dumps(custom_input),
                prediction_label,
                prediction_name,
                input_mode,
                explanation_summary,
                confidence
            ))
            conn.commit()
            conn.close()

            flash(f'Prediction successful: {prediction_name}', 'success')
            return render_template(
                'predict.html',
                result=prediction_name,
                input_data=custom_input,
                explanation_summary=explanation_summary,
                prediction_mode=input_mode,
                confidence=confidence,
                top_predictions=top_predictions,
                rare_smells=sorted(RARE_SMELLS)
            )

        except Exception as e:
            flash(f'Prediction failed: {str(e)}', 'error')
            return redirect(url_for('predict'))

    return render_template(
        'predict.html',
        prediction_mode='simple',
        rare_smells=sorted(RARE_SMELLS),
        top_predictions=[]
    )

@app.route('/history')
def history():
    if 'username' not in session:
        flash('You must be logged in to view history.', 'error')
        return redirect(url_for('login'))

    username = session['username']
    conn = get_db_connection()
    c = conn.cursor()
    c.execute('''
        SELECT input_data, prediction_label, prediction_name, prediction_mode, explanation_summary, confidence, created_at
        FROM predictions
        WHERE username = ?
        ORDER BY created_at DESC
    ''', (username,))
    records = c.fetchall()
    conn.close()

    history_data = []
    for r in records:
        parsed_input = parse_json_safe(r["input_data"])
        history_data.append({
            "input_data": parsed_input,
            "prediction_label": r["prediction_label"],
            "prediction_name": r["prediction_name"],
            "prediction_mode": r["prediction_mode"],
            "explanation_summary": r["explanation_summary"],
            "confidence": r["confidence"],
            "created_at": r["created_at"]
        })

    return render_template('history.html', history=history_data, username=username)

@app.route('/analytics')
def analytics():
    if 'username' not in session:
        flash('You must be logged in to view analytics.', 'error')
        return redirect(url_for('login'))

    username = session['username']

    conn = get_db_connection()
    c = conn.cursor()
    c.execute('''
        SELECT prediction_label, COUNT(*) as count
        FROM predictions
        WHERE username = ?
        GROUP BY prediction_label
    ''', (username,))
    rows = c.fetchall()
    conn.close()

    labels = []
    counts = []

    for r in rows:
        label_id = r['prediction_label']
        count = r['count']

        label_name = CODE_SMELL_MAP.get(label_id, f"Label {label_id}")
        labels.append(label_name)
        counts.append(count)

    return render_template('analytics.html', labels=json.dumps(labels), counts=json.dumps(counts), username=username)


@app.route('/datascience')
def datascience():
    return render_template('datascience.html')

@app.route('/dataclean')
def dataclean():
    return render_template('data_clean.html')

@app.route('/exsisting')
def exsisting():
    return render_template('exsisting.html')

@app.route('/proposed')
def proposed():
    return render_template('proposed.html')

if __name__ == '__main__':
    debug_mode = os.getenv("FLASK_DEBUG", "0") == "1"
    host = os.getenv("FLASK_RUN_HOST", "127.0.0.1")
    port = int(os.getenv("FLASK_RUN_PORT", "5000"))
    app.run(host=host, port=port, debug=debug_mode)
