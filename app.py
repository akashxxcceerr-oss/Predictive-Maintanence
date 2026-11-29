"""
app.py  –  Maintenova Flask Application
────────────────────────────────────────
Predictive Maintenance of Industrial Machinery

Routes
──────
  GET  /                  – Main Dashboard
  GET  /machines          – Machine Monitoring
  GET  /predict-page      – Failure Prediction UI
  GET  /analytics         – Failure Analytics
  GET  /history           – Maintenance History
  GET  /ibm-cloud         – IBM Cloud Integration Status

API
───
  POST /predict           – ML prediction (JSON)
  GET  /health            – Health check
  GET  /metrics           – Model metrics JSON
  GET  /api/dashboard     – Dashboard statistics
  GET  /api/machines      – Machine data from dataset
  GET  /api/analytics     – Analytics data (charts)
  GET  /api/ibm-status    – IBM Cloud service status
"""

import os
import sys
import json
import logging
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from flask import Flask, request, jsonify, render_template, send_from_directory
from dotenv import load_dotenv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from feature_engineering import engineer_features, FEATURE_COLS_ENGINEERED

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.getenv("LOG_FILE", "outputs/flask.log"), mode="a"),
    ],
)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# ── Directories ───────────────────────────────────────────────────────────────
MODEL_DIR  = os.getenv("MODEL_DIR",  "models/")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "outputs/")
DATA_PATH  = os.getenv("DATA_PATH",  "data/predictive_maintenance.csv")

# ── Load model & scaler ────────────────────────────────────────────────────────
def _load_artifacts():
    model_path  = os.path.join(MODEL_DIR, "best_model.joblib")
    scaler_path = os.path.join(MODEL_DIR, "scaler.joblib")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}.")
    clf    = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    logger.info("Model and scaler loaded from %s", MODEL_DIR)
    return clf, scaler

try:
    CLF, SCALER = _load_artifacts()
    MODEL_READY = True
except Exception as exc:
    logger.error("Failed to load model artifacts: %s", exc)
    CLF, SCALER = None, None
    MODEL_READY = False

LABEL_MAP = {
    0: "No Failure",
    1: "Heat Dissipation Failure",
    2: "Overstrain Failure",
    3: "Power Failure",
    4: "Tool Wear Failure",
    5: "Random Failures",
}

FAILURE_CODES = {
    0: "—",
    1: "HDF",
    2: "OSF",
    3: "PWF",
    4: "TWF",
    5: "RNF",
}

# ── Load metrics ───────────────────────────────────────────────────────────────
def _load_metrics():
    path = os.path.join(OUTPUT_DIR, "metrics_summary.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}

def _load_eval_report():
    path = os.path.join(OUTPUT_DIR, "evaluation_report.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}

METRICS     = _load_metrics()
EVAL_REPORT = _load_eval_report()

# ── Load dataset (cached) ─────────────────────────────────────────────────────
_df_cache = None

def _load_dataset():
    global _df_cache
    if _df_cache is not None:
        return _df_cache
    if not os.path.exists(DATA_PATH):
        return None
    try:
        df = pd.read_csv(DATA_PATH)
        rename = {
            "Air temperature [K]":     "air_temp_k",
            "Process temperature [K]": "proc_temp_k",
            "Rotational speed [rpm]":  "rot_speed_rpm",
            "Torque [Nm]":             "torque_nm",
            "Tool wear [min]":         "tool_wear_min",
            "Type":                    "machine_type",
            "Failure Type":            "failure_type",
        }
        df.rename(columns=rename, inplace=True)
        _df_cache = df
        return df
    except Exception as e:
        logger.error("Dataset load error: %s", e)
        return None

# ── IBM Cloud credential check ────────────────────────────────────────────────
def _ibm_status():
    wml_key      = bool(os.getenv("IBM_WML_API_KEY",       "").strip())
    wml_url      = bool(os.getenv("IBM_WML_URL",           "").strip())
    wml_space    = bool(os.getenv("IBM_WML_SPACE_ID",      "").strip())
    wml_model    = bool(os.getenv("IBM_WML_MODEL_UID",     "").strip())
    wml_deploy   = bool(os.getenv("IBM_WML_DEPLOYMENT_UID","").strip())
    cos_key      = bool(os.getenv("IBM_COS_API_KEY",       "").strip())
    cos_crn      = bool(os.getenv("IBM_COS_INSTANCE_CRN",  "").strip())
    cos_endpoint = bool(os.getenv("IBM_COS_ENDPOINT",      "").strip())
    cos_bucket   = bool(os.getenv("IBM_COS_BUCKET_NAME",   "").strip())

    wml_configured = wml_key and wml_url and wml_space
    cos_configured = cos_key and cos_crn

    return {
        "wml": {
            "configured":    wml_configured,
            "api_key_set":   wml_key,
            "url_set":       wml_url,
            "space_set":     wml_space,
            "model_stored":  wml_model,
            "deployed":      wml_deploy,
            "url":           os.getenv("IBM_WML_URL", ""),
            "model_uid":     os.getenv("IBM_WML_MODEL_UID",     "")[:8] + "…" if wml_model else "",
            "deployment_uid":os.getenv("IBM_WML_DEPLOYMENT_UID","")[:8] + "…" if wml_deploy else "",
        },
        "cos": {
            "configured":   cos_configured,
            "api_key_set":  cos_key,
            "crn_set":      cos_crn,
            "endpoint_set": cos_endpoint,
            "bucket":       os.getenv("IBM_COS_BUCKET_NAME", "predictive-maintenance-bucket"),
            "endpoint":     os.getenv("IBM_COS_ENDPOINT",    ""),
        },
        "sdk": {
            "wml_available": _check_pkg("ibm_watson_machine_learning"),
            "cos_available": _check_pkg("ibm_boto3"),
        },
    }

def _check_pkg(name):
    try:
        __import__(name)
        return True
    except ImportError:
        return False

def _ibm_configured():
    """Quick check: are IBM credentials present?"""
    wml_ok = bool(os.getenv("IBM_WML_API_KEY","").strip() and
                  os.getenv("IBM_WML_URL","").strip() and
                  os.getenv("IBM_WML_SPACE_ID","").strip())
    cos_ok = bool(os.getenv("IBM_COS_API_KEY","").strip() and
                  os.getenv("IBM_COS_INSTANCE_CRN","").strip())
    return wml_ok or cos_ok

@app.context_processor
def inject_globals():
    """Make model_ready and ibm_any_configured available in every template."""
    return {
        "model_ready":        MODEL_READY,
        "ibm_any_configured": _ibm_configured(),
    }

# ─────────────────────────────────────────────────────────────────────────────
# Page Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/")
def dashboard():
    best_model = METRICS.get("best_model", "—")
    best_m     = METRICS.get(best_model, {})
    return render_template(
        "dashboard.html",
        model_ready = MODEL_READY,
        best_model  = best_model,
        accuracy    = best_m.get("accuracy", 0),
        f1_weighted = best_m.get("f1_weighted", 0),
        metrics     = METRICS,
        eval_report = EVAL_REPORT,
    )


@app.route("/machines")
def machines():
    return render_template("machines.html", model_ready=MODEL_READY)


@app.route("/predict-page")
def predict_page():
    best_model = METRICS.get("best_model", "—")
    best_m     = METRICS.get(best_model, {})
    return render_template(
        "predict.html",
        model_ready = MODEL_READY,
        best_model  = best_model,
        accuracy    = best_m.get("accuracy", 0),
    )


@app.route("/analytics")
def analytics():
    return render_template(
        "analytics.html",
        model_ready = MODEL_READY,
        metrics     = METRICS,
        eval_report = EVAL_REPORT,
    )


@app.route("/history")
def history():
    return render_template("history.html", model_ready=MODEL_READY)


@app.route("/ibm-cloud")
def ibm_cloud():
    status = _ibm_status()
    return render_template("ibm_cloud.html", model_ready=MODEL_READY, ibm=status)


# ─────────────────────────────────────────────────────────────────────────────
# Prediction API
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/predict", methods=["POST"])
def predict():
    """
    JSON body (all fields required):
      {
        "machine_type":   "M",
        "air_temp_k":     298.5,
        "proc_temp_k":    308.7,
        "rot_speed_rpm":  1551,
        "torque_nm":      42.8,
        "tool_wear_min":  0
      }
    """
    if not MODEL_READY:
        return jsonify({"error": "Model not loaded. Run: python main.py --pipeline train"}), 503

    body = request.get_json(force=True, silent=True)
    if not body:
        return jsonify({"error": "Invalid JSON body"}), 400

    required = ["machine_type", "air_temp_k", "proc_temp_k",
                "rot_speed_rpm", "torque_nm", "tool_wear_min"]
    missing = [f for f in required if f not in body]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        # Validate ranges
        vf = {
            "air_temp_k":    (200, 400),
            "proc_temp_k":   (200, 400),
            "rot_speed_rpm": (0,   6000),
            "torque_nm":     (0,   300),
            "tool_wear_min": (0,   500),
        }
        for field, (lo, hi) in vf.items():
            v = float(body[field])
            if not (lo <= v <= hi):
                return jsonify({"error": f"{field} out of valid range [{lo}, {hi}]"}), 400

        row = pd.DataFrame([{
            "machine_type":  str(body["machine_type"]).upper(),
            "air_temp_k":    float(body["air_temp_k"]),
            "proc_temp_k":   float(body["proc_temp_k"]),
            "rot_speed_rpm": float(body["rot_speed_rpm"]),
            "torque_nm":     float(body["torque_nm"]),
            "tool_wear_min": float(body["tool_wear_min"]),
        }])

        row["machine_type_encoded"] = row["machine_type"].map(
            {"L": 0, "M": 1, "H": 2}
        ).fillna(1)

        row  = engineer_features(row)
        X    = row[FEATURE_COLS_ENGINEERED].values
        X_sc = SCALER.transform(X)

        pred  = int(CLF.predict(X_sc)[0])
        label = LABEL_MAP.get(pred, "Unknown")

        response = {
            "class_id": pred,
            "label":    label,
            "code":     FAILURE_CODES.get(pred, "—"),
        }

        if hasattr(CLF, "predict_proba"):
            proba = CLF.predict_proba(X_sc)[0]
            response["probabilities"] = {
                LABEL_MAP.get(i, str(i)): round(float(p), 4)
                for i, p in enumerate(proba)
            }
            response["confidence"] = round(float(max(proba)), 4)

        logger.info("Prediction: %s (class=%d)", label, pred)
        return jsonify(response)

    except Exception as exc:
        logger.error("Prediction error: %s", exc, exc_info=True)
        return jsonify({"error": str(exc)}), 500


# ─────────────────────────────────────────────────────────────────────────────
# Data APIs
# ─────────────────────────────────────────────────────────────────────────────

@app.route("/health")
def health():
    return jsonify({
        "status":      "ok" if MODEL_READY else "degraded",
        "model_ready": MODEL_READY,
        "best_model":  METRICS.get("best_model", "unknown"),
        "timestamp":   datetime.utcnow().isoformat() + "Z",
    })


@app.route("/metrics")
def metrics_endpoint():
    return jsonify(METRICS)


@app.route("/api/dashboard")
def api_dashboard():
    """Return aggregated stats for the dashboard overview cards."""
    df = _load_dataset()
    if df is None:
        return jsonify({"error": "Dataset not available"}), 503

    total_machines = len(df)
    failure_mask   = df.get("Target", pd.Series(dtype=int)) != 0

    if "Target" in df.columns:
        total_failures   = int(failure_mask.sum())
        normal_ops       = total_machines - total_failures
        failure_rate     = round(total_failures / total_machines * 100, 2) if total_machines else 0
    else:
        total_failures = 0
        normal_ops     = total_machines
        failure_rate   = 0.0

    # Failure type distribution
    failure_dist = {}
    if "failure_type" in df.columns:
        failure_dist = df["failure_type"].value_counts().to_dict()

    # Machine type distribution
    type_dist = {}
    if "machine_type" in df.columns:
        type_dist = df["machine_type"].value_counts().to_dict()

    # Temperature averages
    stats = {}
    for col in ["air_temp_k", "proc_temp_k", "rot_speed_rpm", "torque_nm", "tool_wear_min"]:
        if col in df.columns:
            stats[col] = {
                "mean": round(float(df[col].mean()), 2),
                "min":  round(float(df[col].min()),  2),
                "max":  round(float(df[col].max()),  2),
                "std":  round(float(df[col].std()),  2),
            }

    return jsonify({
        "total_machines":  total_machines,
        "normal_ops":      normal_ops,
        "total_failures":  total_failures,
        "failure_rate":    failure_rate,
        "machines_at_risk": int(df[failure_mask].shape[0]) if "Target" in df.columns else 0,
        "failure_dist":    failure_dist,
        "type_dist":       type_dist,
        "sensor_stats":    stats,
        "model_ready":     MODEL_READY,
        "best_model":      METRICS.get("best_model", "—"),
        "best_accuracy":   METRICS.get(METRICS.get("best_model",""), {}).get("accuracy", 0),
    })


@app.route("/api/machines")
def api_machines():
    """Return machine records for the monitoring table."""
    df = _load_dataset()
    if df is None:
        return jsonify({"error": "Dataset not available"}), 503

    page        = int(request.args.get("page",   1))
    limit       = int(request.args.get("limit",  50))
    mtype       = request.args.get("type",    "")
    fail        = request.args.get("failure", "")
    status_filt = request.args.get("status",  "")

    sub = df.copy()
    if mtype and "machine_type" in sub.columns:
        sub = sub[sub["machine_type"].str.upper() == mtype.upper()]
    if fail and "failure_type" in sub.columns:
        sub = sub[sub["failure_type"] == fail]
    # Status filter: Healthy / Warning / Failure
    if status_filt and "Target" in sub.columns:
        tw_col = "tool_wear_min" if "tool_wear_min" in sub.columns else None
        if status_filt == "Failure":
            sub = sub[sub["Target"] != 0]
        elif status_filt == "Healthy" and tw_col:
            sub = sub[(sub["Target"] == 0) & (sub[tw_col] <= 200)]
        elif status_filt == "Warning" and tw_col:
            sub = sub[(sub["Target"] == 0) & (sub[tw_col] > 200)]

    total = len(sub)
    start = (page - 1) * limit
    end   = start + limit
    page_df = sub.iloc[start:end]

    def health_status(row):
        if "Target" in row and row["Target"] != 0:
            return "Failure"
        tw = row.get("tool_wear_min", 0)
        if tw > 200:
            return "Warning"
        return "Healthy"

    records = []
    for _, row in page_df.iterrows():
        records.append({
            "udi":         int(row.get("UDI", 0)),
            "product_id":  str(row.get("Product ID", "—")),
            "machine_type":str(row.get("machine_type", "—")),
            "air_temp":    round(float(row.get("air_temp_k", 0)), 1),
            "proc_temp":   round(float(row.get("proc_temp_k", 0)), 1),
            "rot_speed":   int(row.get("rot_speed_rpm", 0)),
            "torque":      round(float(row.get("torque_nm", 0)), 1),
            "tool_wear":   int(row.get("tool_wear_min", 0)),
            "failure_type":str(row.get("failure_type", "No Failure")),
            "status":      health_status(row),
        })

    return jsonify({"records": records, "total": total, "page": page, "limit": limit})


@app.route("/api/analytics")
def api_analytics():
    """Return aggregated data for analytics charts."""
    df = _load_dataset()
    if df is None:
        return jsonify({"error": "Dataset not available"}), 503

    # Failure distribution
    failure_dist = {}
    if "failure_type" in df.columns:
        failure_dist = df["failure_type"].value_counts().to_dict()

    # Machine type failure rate
    type_failure = {}
    if "machine_type" in df.columns and "Target" in df.columns:
        for t in df["machine_type"].unique():
            sub = df[df["machine_type"] == t]
            rate = round(sub["Target"].mean() * 100, 2)
            type_failure[t] = rate

    # Tool wear buckets  (7 edges → 6 labels)
    tw_bins   = [0, 50, 100, 150, 200, 250, 10000]
    tw_labels = ["0-50", "50-100", "100-150", "150-200", "200-250", "250+"]
    tw_dist   = {}
    if "tool_wear_min" in df.columns:
        cuts = pd.cut(df["tool_wear_min"], bins=tw_bins, labels=tw_labels, right=False)
        tw_dist = cuts.value_counts().reindex(tw_labels).fillna(0).astype(int).to_dict()

    # Speed distribution  (8 edges → 7 labels)
    spd_bins   = [0, 1000, 1200, 1400, 1600, 1800, 2000, 10000]
    spd_labels = ["<1000","1000-1200","1200-1400","1400-1600","1600-1800","1800-2000",">2000"]
    spd_dist   = {}
    if "rot_speed_rpm" in df.columns:
        cuts = pd.cut(df["rot_speed_rpm"], bins=spd_bins, labels=spd_labels, right=False)
        spd_dist = cuts.value_counts().reindex(spd_labels).fillna(0).astype(int).to_dict()

    # Sensor correlations with failure
    correlations = {}
    if "Target" in df.columns:
        for col in ["air_temp_k", "proc_temp_k", "rot_speed_rpm", "torque_nm", "tool_wear_min"]:
            if col in df.columns:
                correlations[col] = round(float(df[col].corr(df["Target"])), 4)

    # Feature importance from model
    feat_importance = {}
    if MODEL_READY and hasattr(CLF, "feature_importances_"):
        feat_importance = {
            FEATURE_COLS_ENGINEERED[i]: round(float(v), 4)
            for i, v in enumerate(CLF.feature_importances_)
        }

    return jsonify({
        "failure_dist":    failure_dist,
        "type_failure":    type_failure,
        "tw_dist":         tw_dist,
        "spd_dist":        spd_dist,
        "correlations":    correlations,
        "feat_importance": feat_importance,
        "metrics":         METRICS,
        "eval_report":     EVAL_REPORT,
    })


@app.route("/api/ibm-status")
def api_ibm_status():
    """Return IBM Cloud service connection status."""
    return jsonify(_ibm_status())


@app.route("/outputs/<path:filename>")
def serve_output(filename):
    """Serve pre-generated analysis charts from the outputs directory."""
    return send_from_directory(OUTPUT_DIR, filename)


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port  = int(os.getenv("PORT", 5000))
    debug = os.getenv("FLASK_DEBUG", "false").lower() == "true"
    logger.info("Starting Maintenova – Predictive Maintenance API on port %d", port)
    app.run(host="0.0.0.0", port=port, debug=debug)
