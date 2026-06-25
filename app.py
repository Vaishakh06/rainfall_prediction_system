from flask import Flask, request, jsonify, render_template, make_response
import json
import os
import pickle
import threading
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime
from io import StringIO
from pathlib import Path
import io

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

# use predict_from_features for centralized prediction
from predict import predict_from_features

app = Flask(__name__)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "Alice Springs.csv"
CLEANED_DATA_PATH = PROJECT_DIR / "cleaned_dataset.csv"
MODEL_PATH = PROJECT_DIR / "rainfall_model.pkl"
STATIC_DIR = PROJECT_DIR / "static"
RESULTS_PATH = STATIC_DIR / "results.json"
IMPORTANT_FEATURES = [
    "RH2M", "GWETTOP", "QV2M",
    "ALLSKY_SFC_SW_DWN", "T2MDEW",
    "T2M_MIN", "DOY", "WS2M"
]


def ensure_results_payload(payload=None):
    """Create or refresh a safe dashboard payload in static/results.json."""
    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    default_payload = {
        "best_model": "N/A",
        "metrics_future": {
            "r2": None,
            "rmse": None,
            "mae": None,
            "mse": None,
        },
        "model_comparison": {},
        "pca_top5": [],
        "future_predictions": [],
        "graphs": ["static/graph1.png", "static/graph2.png", "static/graph3.png"],
        "timestamp": None,
        "message": "Results not available. Run training."
    }

    if payload is not None:
        default_payload.update(payload)
    elif RESULTS_PATH.exists():
        try:
            with open(RESULTS_PATH, encoding="utf-8") as f:
                existing = json.load(f)
            if isinstance(existing, dict):
                default_payload.update(existing)
        except Exception:
            pass

    if not default_payload.get("graphs"):
        default_payload["graphs"] = ["static/graph1.png", "static/graph2.png", "static/graph3.png"]

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(default_payload, f, indent=2)

    return default_payload


def load_results():
    """Return parsed results.json or a default dict if missing/malformed."""
    try:
        with open(RESULTS_PATH, encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return ensure_results_payload()


def _num(value):
    try:
        return float(value)
    except Exception:
        return None


def _make_serializable(value):
    if isinstance(value, dict):
        return {str(k): _make_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_make_serializable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value


ensure_results_payload()


def run_training():
    """Train the rainfall model, generate graphs, and save artifacts."""
    os.chdir(PROJECT_DIR)
    STATIC_DIR.mkdir(parents=True, exist_ok=True)

    lock_path = STATIC_DIR / "training.lock"
    log_path = STATIC_DIR / "train.log"

    try:
        with open(DATA_PATH, "r", encoding="utf-8") as f:
            lines = f.readlines()

        for i, line in enumerate(lines):
            if line.startswith("YEAR"):
                start = i
                break
        else:
            raise ValueError("Could not find YEAR header in data file")

        df = pd.read_csv(StringIO("".join(lines[start:])))
        df.columns = df.columns.str.strip()

        print("✅ DATA LOADED")

        df.replace(-999, np.nan, inplace=True)
        df.fillna(df.mean(), inplace=True)
        df.to_csv(CLEANED_DATA_PATH, index=False)

        df["DATE"] = pd.to_datetime(df["YEAR"], format="%Y") + pd.to_timedelta(df["DOY"] - 1, unit="D")
        df["MONTH"] = df["DATE"].dt.month

        def get_season(month):
            if month in [12, 1, 2]:
                return 0
            if month in [3, 4, 5]:
                return 1
            if month in [6, 7, 8]:
                return 2
            return 3

        df["SEASON"] = df["MONTH"].apply(get_season)

        all_years = df[(df["YEAR"] >= 1995) & (df["YEAR"] <= 2020)]["YEAR"].unique()

        np.random.seed(42)
        np.random.shuffle(all_years)

        split = int(0.8 * len(all_years))
        train_years = all_years[:split]
        test_years = all_years[split:]

        train_df = df[df["YEAR"].isin(train_years)]
        test_df = df[df["YEAR"].isin(test_years)]
        future_df = df[df["YEAR"] >= 2021]

        X_train = train_df.drop(["PRECTOTCORR", "DATE"], axis=1)
        y_train = train_df["PRECTOTCORR"]

        X_test = test_df.drop(["PRECTOTCORR", "DATE"], axis=1)
        y_test = test_df["PRECTOTCORR"]

        rf_temp = RandomForestRegressor(n_estimators=300, max_depth=15, random_state=42)
        rf_temp.fit(X_train, y_train)

        print("\n🔥 FEATURE IMPORTANCE")
        for name, val in zip(X_train.columns, rf_temp.feature_importances_):
            print(name, ":", round(val, 3))

        X_train = X_train[IMPORTANT_FEATURES]
        X_test = X_test[IMPORTANT_FEATURES]

        models = {
            "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=15, random_state=42),
            "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, max_depth=5),
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(max_depth=15, random_state=42),
            "KNN": KNeighborsRegressor(n_neighbors=5),
            "XGBoost": XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42),
            "LightGBM": LGBMRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)
        }

        results = {}
        for name, model in models.items():
            model.fit(X_train, y_train)
            train_pred = np.maximum(model.predict(X_train), 0)
            test_pred = np.maximum(model.predict(X_test), 0)
            results[name] = {"train": train_pred, "test": test_pred}

        def evaluate(y_true, y_pred):
            r2 = r2_score(y_true, y_pred)
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mae = mean_absolute_error(y_true, y_pred)
            mse = mean_squared_error(y_true, y_pred)
            return r2, rmse, mae, mse

        print("\n📊 MODEL COMPARISON")
        model_scores = {}
        for name in models:
            train_metrics = evaluate(y_train, results[name]["train"])
            test_metrics = evaluate(y_test, results[name]["test"])
            model_scores[name] = test_metrics
            print(f"\n{name}")
            print("Train:", train_metrics)
            print("Test :", test_metrics)

        best_name = max(model_scores, key=lambda x: model_scores[x][0])
        best_model = models[best_name]
        best_pred = results[best_name]["test"]
        print("\n🏆 BEST MODEL:", best_name)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_train)
        pca = PCA()
        pca.fit(X_scaled)
        print("\n📉 PCA Variance Top 5")
        print(pca.explained_variance_ratio_[:5])

        FUTURE_YEARS = list(range(2021, 2026))
        SAMPLE_YEARS = 3
        np.random.seed(42)

        if SAMPLE_YEARS is None:
            selected_future_df = future_df.copy()
            sampled_years = sorted(selected_future_df["YEAR"].unique().tolist())
        else:
            sampled_years = list(np.random.choice(FUTURE_YEARS, size=min(SAMPLE_YEARS, len(FUTURE_YEARS)), replace=False))
            selected_future_df = future_df[future_df["YEAR"].isin(sampled_years)].copy()

        X_future = selected_future_df.drop(["PRECTOTCORR", "DATE"], axis=1)
        y_future = selected_future_df["PRECTOTCORR"]
        X_future = X_future[IMPORTANT_FEATURES]
        future_pred = np.maximum(best_model.predict(X_future), 0)

        results_future = selected_future_df[["YEAR", "DOY"]].copy()
        results_future["Actual"] = y_future.values
        results_future["Predicted"] = future_pred

        print("\n📅 FUTURE PREDICTIONS (sampled years)")
        print(results_future.head())

        r2_f = r2_score(y_future, future_pred)
        rmse_f = np.sqrt(mean_squared_error(y_future, future_pred))
        mae_f = mean_absolute_error(y_future, future_pred)
        mse_f = mean_squared_error(y_future, future_pred)

        print("\n📊 FUTURE DATA PERFORMANCE (sampled years)")
        print("R2 Score :", r2_f)
        print("RMSE     :", rmse_f)
        print("MAE      :", mae_f)
        print("MSE      :", mse_f)

        plt.figure(figsize=(10, 5))
        plt.plot(y_test.values[:100], label="Actual")
        plt.plot(best_pred[:100], label="Predicted")
        plt.title("Actual vs Predicted Rainfall")
        plt.legend()
        plt.grid(True)
        plt.savefig(STATIC_DIR / "graph1.png")
        plt.close()

        plt.figure(figsize=(12, 5))
        plt.plot(test_df["DATE"].values[:200], y_test.values[:200], label="Actual")
        plt.plot(test_df["DATE"].values[:200], best_pred[:200], label="Predicted")
        plt.title("Time Series Rainfall Prediction")
        plt.legend()
        plt.grid(True)
        plt.xticks(rotation=45)
        plt.savefig(STATIC_DIR / "graph2.png")
        plt.close()

        residuals = y_test.values - best_pred
        plt.figure(figsize=(10, 5))
        plt.scatter(best_pred, residuals, alpha=0.6)
        plt.axhline(y=0, linestyle="--")
        plt.title("Residual Plot")
        plt.grid(True)
        plt.savefig(STATIC_DIR / "graph3.png")
        plt.close()

        with open(MODEL_PATH, "wb") as f:
            pickle.dump(best_model, f)

        print("\n✅ MODEL SAVED")

        summary = {
            "best_model": best_name,
            "r2_score": r2_f,
            "rmse": rmse_f,
            "mae": mae_f
        }

        with open(RESULTS_PATH, "w", encoding="utf-8") as f:
            json.dump(summary, f)

        model_comparison = {}
        for name in models:
            train_metrics = evaluate(y_train, results[name]["train"])
            test_metrics = evaluate(y_test, results[name]["test"])
            model_comparison[name] = {
                "train": {
                    "r2": _num(train_metrics[0]),
                    "rmse": _num(train_metrics[1]),
                    "mae": _num(train_metrics[2]),
                    "mse": _num(train_metrics[3])
                },
                "test": {
                    "r2": _num(test_metrics[0]),
                    "rmse": _num(test_metrics[1]),
                    "mae": _num(test_metrics[2]),
                    "mse": _num(test_metrics[3])
                }
            }

        pca_top5 = [_num(x) for x in pca.explained_variance_ratio_[:5].tolist()]
        future_list = []
        for _, row in results_future.iterrows():
            future_list.append({
                "year": int(row["YEAR"]),
                "doy": int(row["DOY"]),
                "actual": _num(row["Actual"]),
                "predicted": _num(row["Predicted"])
            })

        results_payload = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "best_model": best_name,
            "metrics_future": {
                "r2": _num(r2_f),
                "rmse": _num(rmse_f),
                "mae": _num(mae_f),
                "mse": _num(mse_f)
            },
            "model_comparison": model_comparison,
            "pca_top5": pca_top5,
            "future_predictions": future_list,
            "graphs": ["static/graph1.png", "static/graph2.png", "static/graph3.png"]
        }
        results_payload["sampled_years"] = [int(x) for x in sampled_years]
        ensure_results_payload(_make_serializable(results_payload))

        return results_payload
    finally:
        if lock_path.exists():
            lock_path.unlink()


@app.route('/results')
def results():
    response = make_response(jsonify(load_results()))
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response


@app.route('/train', methods=['GET', 'POST'])
def train():
    """Trigger training in the background and return immediately."""
    STATIC_DIR.mkdir(parents=True, exist_ok=True)

    lock_path = STATIC_DIR / "training.lock"
    log_path = STATIC_DIR / "train.log"

    if lock_path.exists():
        return jsonify({"status": "running", "message": "Training is already running"}), 409

    try:
        lock_path.touch()
        with open(log_path, "a", encoding="utf-8") as log_handle:
            log_handle.write(f"\n[{datetime.utcnow().isoformat()}Z] Training started\n")

        def _run_training_worker():
            try:
                stream = io.StringIO()
                with redirect_stdout(stream), redirect_stderr(stream):
                    run_training()
                with open(log_path, "a", encoding="utf-8") as log_handle:
                    log_handle.write(stream.getvalue())
                    log_handle.write(f"\n[{datetime.utcnow().isoformat()}Z] Training completed\n")
            except Exception as exc:
                with open(log_path, "a", encoding="utf-8") as log_handle:
                    log_handle.write(f"\nTraining failed: {exc}\n")
            finally:
                if lock_path.exists():
                    lock_path.unlink()

        threading.Thread(target=_run_training_worker, daemon=True).start()
        return jsonify({"status": "started", "message": "Training started in background"})
    except Exception as e:
        if lock_path.exists():
            lock_path.unlink()
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/train_status')
def train_status():
    lock_path = STATIC_DIR / "training.lock"
    log_path = STATIC_DIR / "train.log"

    running = lock_path.exists()

    tail = ""
    try:
        if log_path.exists():
            with open(log_path, "rb") as f:
                f.seek(0, os.SEEK_END)
                size = f.tell()
                to_read = min(size, 5000)
                f.seek(size - to_read)
                tail = f.read().decode("utf-8", errors="ignore")
    except Exception:
        tail = "(could not read log)"

    response = make_response(jsonify({"running": running, "log": tail}))
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response


@app.route('/')
def home():
    response = make_response(render_template("index.html"))
    response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response


@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    if data is None:
        return jsonify({"error": "Missing JSON body"}), 400

    try:
        if isinstance(data, list):
            pred = predict_from_features(data)
        elif isinstance(data, dict):
            pred = predict_from_features(data)
        else:
            return jsonify({"error": "Invalid input format; send JSON object or array"}), 400

        response = make_response(jsonify({"prediction": round(float(pred), 2)}))
        response.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
        response.headers['Pragma'] = 'no-cache'
        response.headers['Expires'] = '0'
        return response
    except FileNotFoundError:
        return jsonify({"error": "Model not found. Please run training first."}), 404
    except ValueError as e:
        return jsonify({"error": "Invalid input; " + str(e)}), 400
    except Exception as e:
        return jsonify({"error": "Prediction failed", "message": str(e)}), 500


def run_app():
    preferred_port = int(os.environ.get("PORT", "5000"))
    candidate_ports = [preferred_port]
    if preferred_port == 5000:
        candidate_ports.append(5001)

    last_error = None
    for port in candidate_ports:
        try:
            print(f"Starting Flask app on http://127.0.0.1:{port}")
            app.run(host='127.0.0.1', port=port, debug=False, use_reloader=False)
            return
        except OSError as exc:
            last_error = exc
            if "Address already in use" not in str(exc):
                raise

    raise RuntimeError(f"Unable to start Flask app: {last_error}")


if __name__ == '__main__':
    run_app()