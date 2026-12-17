import pickle
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template
from sklearn.metrics import silhouette_score

from climate import climate_bp
from data_gen import generate_batch, random_batch_size

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "meteo.db"
MODEL_PATH = BASE_DIR / "model.pkl"

app = Flask(__name__)
app.register_blueprint(climate_bp, url_prefix="/api")


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def add_new_batch(n=None):
    """Генерация и запись в таблицу history новых показаний метеостанции.
    Возвращает список добавленных строк (Temperature, Humidity).
    """
    if n is None:
        n = random_batch_size()
    rows = generate_batch(n)
    conn = get_db()
    cur = conn.cursor()
    cur.executemany(
        "INSERT INTO history (Temperature, Humidity) VALUES (?, ?)", rows
    )
    conn.commit()
    conn.close()
    return rows


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/training_logs", methods=["GET"])
def get_training_logs():
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT * FROM training_logs ORDER BY id DESC LIMIT 10")
    logs = [dict(row) for row in cur.fetchall()]
    conn.close()
    return jsonify(logs)


@app.route("/api/train", methods=["POST"])
def train_model():
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    new_version = 1

    try:
        # 1. Загружаем текущую модель и версию из model.pkl
        with open(MODEL_PATH, "rb") as f:
            payload = pickle.load(f)

        model = payload["model"]
        current_version = int(payload.get("version", 1))
        new_version = current_version + 1

        # 2. Генерируем новую порцию данных, сохраняем в history и загружаем всю историю из SQLite
        new_rows = add_new_batch()

        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT Temperature, Humidity FROM history")
        all_rows = cur.fetchall()
        conn.close()

        X_all = np.array([[row["Temperature"], row["Humidity"]] for row in all_rows], dtype=float)
        X_new = np.array(new_rows, dtype=float)

        # 3. Дообучаем существующую модель на новой порции данных
        model.partial_fit(X_new)

        # 4. Считаем метрики качества по данным из SQLite
        inertia = float(model.inertia_)
        labels = model.predict(X_all)
        silhouette = float(silhouette_score(X_all, labels))

        # 5. Сохраняем обновлённую модель и новую версию обратно в model.pkl
        with open(MODEL_PATH, "wb") as f:
            pickle.dump({"model": model, "version": new_version}, f)

        # 6. Записываем успешный результат в журнал training_logs
        conn = get_db()
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO training_logs (timestamp, model_version, status, inertia, silhouette) VALUES (?, ?, ?, ?, ?)",
            (now, str(new_version), "success", inertia, silhouette),
        )
        conn.commit()
        conn.close()

        return jsonify({
            "status": "success",
            "version": new_version,
            "inertia": inertia,
            "silhouette": silhouette,
        })

    except Exception as e:
        # При ошибке пишем статус error в training_logs
        conn = get_db()
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO training_logs (timestamp, model_version, status, inertia, silhouette) VALUES (?, ?, ?, ?, ?)",
            (now, str(new_version), f"error: {str(e)}", None, None),
        )
        conn.commit()
        conn.close()
        return jsonify({"status": "error", "message": str(e)}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
