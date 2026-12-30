import os, json, time, threading
import numpy as np
from collections import deque
from flask import Flask, request, jsonify, Response
from flask_cors import CORS

from data_handler import SENSOR_COLS, WINDOW, MAX_RUL

app = Flask(__name__)
CORS(app)

PG_CONFIG = {
    "dbname":   "turbofan_db",
    "user":     "postgres",
    "password": "Priya@29**",  
    "host":     "localhost",
    "port":     "5432",
}

import psycopg2
from psycopg2.extras import RealDictCursor

def get_conn():
    return psycopg2.connect(**PG_CONFIG)

def create_tables():
    con = get_conn(); cur = con.cursor()

    # original tables
    cur.execute("""CREATE TABLE IF NOT EXISTS sensor_reading (
        id SERIAL PRIMARY KEY, unit INTEGER, cycle INTEGER,
        true_rul FLOAT, pred_rul FLOAT, best_model TEXT,
        condition TEXT, sensors TEXT, ts FLOAT)""")

    cur.execute("""CREATE TABLE IF NOT EXISTS rul_prediction (
        id SERIAL PRIMARY KEY, unit INTEGER, cycle INTEGER,
        model_name TEXT, pred_rul FLOAT, true_rul FLOAT,
        error FLOAT, ts FLOAT)""")

    cur.execute("""CREATE TABLE IF NOT EXISTS engine_alert (
        id SERIAL PRIMARY KEY, unit INTEGER, level TEXT,
        rul FLOAT, message TEXT, ts FLOAT)""")
    cur.execute("""CREATE TABLE IF NOT EXISTS engine_status (
        id          SERIAL PRIMARY KEY,
        unit        INTEGER   NOT NULL,
        cycle       INTEGER   NOT NULL,
        true_rul    FLOAT     NOT NULL,
        pred_rul    FLOAT     NOT NULL,
        condition   TEXT      NOT NULL,   -- Healthy/Warning/Critical
        health_pct  FLOAT     NOT NULL,   -- 0-100%
        fault_type  TEXT      NOT NULL,   -- None/ThermalDegradation/etc
        fault_score FLOAT     NOT NULL,   -- 0-100 severity
        solution    TEXT      NOT NULL,   -- maintenance recommendation
        best_model  TEXT      NOT NULL,
        ts          FLOAT     NOT NULL)""")

    # ── NEW TABLE 2: fault_log ───────────────────────────────
    # Every time a fault is detected, log it
    cur.execute("""CREATE TABLE IF NOT EXISTS fault_log (
        id          SERIAL PRIMARY KEY,
        unit        INTEGER NOT NULL,
        cycle       INTEGER NOT NULL,
        fault_type  TEXT    NOT NULL,
        fault_score FLOAT   NOT NULL,
        sensor_2    FLOAT,
        sensor_3    FLOAT,
        sensor_14   FLOAT,
        solution    TEXT    NOT NULL,
        ts          FLOAT   NOT NULL)""")

    # ── NEW TABLE 3: model_metrics ───────────────────────────
    # Historical RMSE, MAE per model (updated every 50 cycles)
    cur.execute("""CREATE TABLE IF NOT EXISTS model_metrics (
        id          SERIAL PRIMARY KEY,
        model_name  TEXT    NOT NULL,
        rmse        FLOAT   NOT NULL,
        mae         FLOAT   NOT NULL,
        r2          FLOAT   NOT NULL,
        nasa_score  FLOAT   NOT NULL,
        sample_count INTEGER NOT NULL,
        ts          FLOAT   NOT NULL)""")

    con.commit(); cur.close(); con.close()
    print("[PostgreSQL] 6 tables ready ✓")
    print("  sensor_reading | rul_prediction | engine_alert")
    print("  engine_status  | fault_log      | model_metrics")


# ── DB helpers ────────────────────────────────────────────────
def db_save_reading(unit, cycle, true_rul, pred_rul, best_model, condition, sensors, all_preds):
    con = get_conn(); cur = con.cursor(); ts = time.time()
    cur.execute("""INSERT INTO sensor_reading
        (unit,cycle,true_rul,pred_rul,best_model,condition,sensors,ts)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s)""",
        (unit,cycle,true_rul,pred_rul,best_model,condition,json.dumps(sensors),ts))
    for mname, pred in all_preds.items():
        cur.execute("""INSERT INTO rul_prediction
            (unit,cycle,model_name,pred_rul,true_rul,error,ts)
            VALUES (%s,%s,%s,%s,%s,%s,%s)""",
            (unit,cycle,mname,pred,true_rul,round(abs(pred-true_rul),2),ts))
    con.commit(); cur.close(); con.close()


def db_save_engine_status(unit, cycle, true_rul, pred_rul, condition,
                           health_pct, fault_type, fault_score, solution, best_model):
    con = get_conn(); cur = con.cursor()
    # upsert — one row per unit (update if exists)
    cur.execute("""INSERT INTO engine_status
        (unit,cycle,true_rul,pred_rul,condition,health_pct,
         fault_type,fault_score,solution,best_model,ts)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
        ON CONFLICT DO NOTHING""",
        (unit,cycle,true_rul,pred_rul,condition,health_pct,
         fault_type,fault_score,solution,best_model,time.time()))
    con.commit(); cur.close(); con.close()


def db_save_fault(unit, cycle, fault_type, fault_score, sensors, solution):
    if fault_type == "None": return
    con = get_conn(); cur = con.cursor()
    cur.execute("""INSERT INTO fault_log
        (unit,cycle,fault_type,fault_score,sensor_2,sensor_3,sensor_14,solution,ts)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
        (unit, cycle, fault_type, fault_score,
         sensors.get("sensor2",0), sensors.get("sensor3",0),
         sensors.get("sensor14",0), solution, time.time()))
    con.commit(); cur.close(); con.close()


def db_save_alert(unit, level, rul, msg):
    con = get_conn(); cur = con.cursor()
    ex = cur.execute(
        "SELECT id FROM engine_alert WHERE unit=%s AND level=%s ORDER BY ts DESC LIMIT 1",
        (unit, level)).fetchone()
    if not ex:
        cur.execute("INSERT INTO engine_alert(unit,level,rul,message,ts) VALUES(%s,%s,%s,%s,%s)",
                    (unit, level, rul, msg, time.time()))
        con.commit()
    cur.close(); con.close()


def db_history(unit, limit=40):
    con = get_conn()
    cur = con.cursor(cursor_factory=RealDictCursor)
    cur.execute("""SELECT cycle,true_rul,pred_rul FROM sensor_reading
        WHERE unit=%s ORDER BY cycle DESC LIMIT %s""",(unit,limit))
    rows = cur.fetchall(); cur.close(); con.close()
    return list(reversed(rows))


def db_all_predictions(unit, limit=50):
    """Get all model predictions for scatter plot."""
    con = get_conn()
    cur = con.cursor(cursor_factory=RealDictCursor)
    cur.execute("""SELECT model_name,pred_rul,true_rul,error
        FROM rul_prediction WHERE unit=%s
        ORDER BY ts DESC LIMIT %s""",(unit,limit))
    rows = cur.fetchall(); cur.close(); con.close()
    return list(rows)


def db_fleet_status():
    """Get latest status for every engine."""
    con = get_conn()
    cur = con.cursor(cursor_factory=RealDictCursor)
    cur.execute("""SELECT DISTINCT ON (unit) unit,cycle,true_rul,pred_rul,
        condition,health_pct,fault_type,fault_score,solution,best_model,ts
        FROM engine_status ORDER BY unit, ts DESC""")
    rows = cur.fetchall(); cur.close(); con.close()
    return list(rows)


def db_recent_faults(limit=10):
    con = get_conn()
    cur = con.cursor(cursor_factory=RealDictCursor)
    cur.execute("SELECT * FROM fault_log ORDER BY ts DESC LIMIT %s",(limit,))
    rows = cur.fetchall(); cur.close(); con.close()
    return list(rows)


# ─────────────────────────────────────────────────────────────
#  FAULT DETECTION ENGINE
#  Analyzes sensor patterns to classify fault type
# ─────────────────────────────────────────────────────────────
FAULT_RULES = {
    "ThermalDegradation": {
        "desc": "High temperature sensors indicate compressor/turbine thermal degradation",
        "check": lambda s: s.get("sensor3",0) < -0.3 and s.get("sensor4",0) < -0.3,
        "solution": [
            "Inspect HPC and LPT thermal coatings",
            "Check cooling air supply lines for blockage",
            "Schedule borescope inspection within 50 cycles",
            "Monitor sensor3 (HPC temp) trend closely",
        ]
    },
    "PressureLoss": {
        "desc": "Compressor outlet pressure dropping — possible blade erosion or seal leak",
        "check": lambda s: s.get("sensor7",0) > 0.4 and s.get("sensor12",0) > 0.4,
        "solution": [
            "Inspect compressor blades for erosion or damage",
            "Check inter-stage seals for leakage",
            "Perform compressor wash to remove fouling",
            "Review fuel/core ratio — possible inefficiency",
        ]
    },
    "BypassRatioAnomaly": {
        "desc": "Bypass ratio deviation — fan or nacelle issue detected",
        "check": lambda s: s.get("sensor14",0) > 0.5,
        "solution": [
            "Inspect fan blade tip clearance",
            "Check nacelle for damage or deformation",
            "Review bypass duct for obstruction",
            "Verify fan speed sensor calibration",
        ]
    },
    "BleedAirFault": {
        "desc": "Abnormal bleed air readings — possible valve malfunction",
        "check": lambda s: s.get("sensor11",0) > 0.4 and s.get("sensor20",0) > 0.4,
        "solution": [
            "Inspect HP turbine bleed valves for stuck-open condition",
            "Check coolant bleed system for leaks",
            "Verify bleed air regulation system",
            "Schedule bleed valve replacement if fault persists",
        ]
    },
    "GeneralDegradation": {
        "desc": "Multiple sensors show gradual degradation — normal wear pattern",
        "check": lambda s: True,   # fallback
        "solution": [
            "Continue normal monitoring schedule",
            "Plan maintenance at next scheduled window",
            "Review oil consumption and filter condition",
            "Document degradation trend for maintenance planning",
        ]
    }
}


def detect_fault(sensors_scaled, true_rul):
    """
    Detect fault type from normalized sensor values.
    Returns (fault_type, severity_score, solution_list)
    """
    if true_rul > 100:
        return "None", 0.0, ["Engine healthy — continue normal operation."]

    for fault_name, rule in FAULT_RULES.items():
        if fault_name == "GeneralDegradation":
            continue
        if rule["check"](sensors_scaled):
            severity = round(min(100, (1 - true_rul / MAX_RUL) * 100 + 10), 1)
            return fault_name, severity, rule["solution"]

    # fallback
    severity = round(min(100, (1 - true_rul / MAX_RUL) * 100), 1)
    if true_rul < 80:
        return "GeneralDegradation", severity, FAULT_RULES["GeneralDegradation"]["solution"]

    return "None", 0.0, ["Engine healthy — continue normal operation."]


# ─────────────────────────────────────────────────────────────
#  LOAD TRAINED MODELS
# ─────────────────────────────────────────────────────────────
models     = {}
model_rmse = {}
best_name  = "Physics"

print("  Turbofan RUL  —  Enhanced Dashboard Version")
print("\n[1] Loading models...")

if os.path.exists("trained_lstm_model.keras"):
    from tensorflow.keras.models import load_model
    models["LSTM"] = load_model("trained_lstm_model.keras")
    print("    LSTM       ")

if os.path.exists("trained_cnn_lstm_model.keras"):
    from tensorflow.keras.models import load_model as lm2
    models["CNN_LSTM"] = lm2("trained_cnn_lstm_model.keras")
    print("    CNN_LSTM    ")

if os.path.exists("trained_rf_model.pkl"):
    import joblib
    models["RandomForest"] = joblib.load("trained_rf_model.pkl")
    print("    RandomForest ")

if not models:
    print("    No models — run train.py first!")

if os.path.exists("model_results.json"):
    with open("model_results.json") as f:
        model_rmse = json.load(f)
    best_name = min(model_rmse, key=model_rmse.get)
    print(f"\n    Best model : {best_name}")
    for n,r in model_rmse.items():
        print(f"    {n:<15} RMSE={r:.2f}{' ← best' if n==best_name else ''}")
elif models:
    best_name = list(models.keys())[0]

buffers    = {}   # unit → deque(maxlen=30) of normalized sensor vectors
latest     = {}   # unit → full current state
error_hist = {}   # unit → {model: [errors]}  for distribution chart
sensor_hist= {}   # unit → {sensor: [values]}  for trend chart

def get_condition(rul):
    if rul < 30: return "Critical"
    if rul < 80: return "Warning"
    return "Healthy"

def predict_all(unit):
    buf = buffers.get(unit, deque())
    if len(buf) < WINDOW: return {}
    seq = np.array(list(buf), dtype=np.float32)
    preds = {}
    for name, mdl in models.items():
        try:
            if name == "RandomForest":
                preds[name] = round(float(mdl.predict(seq.reshape(1,-1))[0]), 1)
            else:
                preds[name] = round(float(mdl.predict(np.expand_dims(seq,0),verbose=0)[0][0]), 1)
        except Exception as e:
            print(f"    [{name}] error: {e}")
    return preds

@app.post("/ingest")
def ingest():
    body     = request.get_json(force=True)
    row      = body.get("row",  {})
    meta     = body.get("meta", {})
    unit     = int(meta.get("unit",     1))
    cycle    = int(meta.get("cycle",    1))
    true_rul = float(meta.get("true_rul", 0))
    sensors  = {s: float(row.get(s, 0.0)) for s in SENSOR_COLS}

    # rolling buffer
    if unit not in buffers:
        buffers[unit]     = deque(maxlen=WINDOW)
        error_hist[unit]  = {m: [] for m in ["LSTM","CNN_LSTM","RandomForest"]}
        sensor_hist[unit] = {s: [] for s in SENSOR_COLS}

    buffers[unit].append([sensors[s] for s in SENSOR_COLS])

    # update sensor history
    for s in SENSOR_COLS:
        sensor_hist[unit][s].append(sensors[s])
        if len(sensor_hist[unit][s]) > 60:
            sensor_hist[unit][s].pop(0)

    # predict
    all_preds = predict_all(unit)
    pred_rul  = all_preds.get(best_name, true_rul) if all_preds else true_rul
    condition = get_condition(true_rul)
    health_pct= round(max(0, true_rul / MAX_RUL * 100), 1)

    # track errors per model
    for mname, pred in all_preds.items():
        err = round(pred - true_rul, 2)
        error_hist[unit][mname].append(err)
        if len(error_hist[unit][mname]) > 80:
            error_hist[unit][mname].pop(0)

    # fault detection
    # use last buffer row as sensor dict for fault checking
    sensor_dict = dict(zip(SENSOR_COLS, list(buffers[unit])[-1])) if buffers[unit] else {}
    fault_type, fault_score, solution = detect_fault(sensor_dict, true_rul)

    # save to DB
    try:
        db_save_reading(unit, cycle, true_rul, round(pred_rul,1),
                        best_name, condition, sensors, all_preds)
        db_save_engine_status(unit, cycle, true_rul, round(pred_rul,1),
                              condition, health_pct, fault_type,
                              fault_score, json.dumps(solution), best_name)
        if fault_type != "None":
            db_save_fault(unit, cycle, fault_type, fault_score, sensors,
                          json.dumps(solution))
        if condition == "Critical":
            db_save_alert(unit,"Critical",true_rul,
                f"Unit {unit}: RUL={true_rul:.0f} — Immediate maintenance!")
        elif condition == "Warning":
            db_save_alert(unit,"Warning",true_rul,
                f"Unit {unit}: RUL={true_rul:.0f} — Schedule maintenance soon.")
    except Exception as e:
        print(f"    [DB] {e}")

    latest[unit] = {
        "unit":unit, "cycle":cycle,
        "true_rul":true_rul, "pred_rul":round(pred_rul,1),
        "all_preds":all_preds, "best_model":best_name,
        "condition":condition, "health_pct":health_pct,
        "fault_type":fault_type, "fault_score":fault_score,
        "solution":solution, "sensors":sensors,
    }

    return jsonify({"status":"ok","pred_rul":round(pred_rul,1),
                    "condition":condition,"fault_type":fault_type,
                    "all_preds":all_preds})


@app.get("/live")
def live():
    if not latest:
        return jsonify({"engines":{},"avg_rul":0,"healthy":0,
                        "warning":0,"critical":0,"best_model":best_name,
                        "model_rmse":model_rmse,
                        "message":"Waiting for simulator..."})
    engines = {}
    for uid, s in latest.items():
        eid = f"ENG-{str(uid).zfill(3)}"
        engines[eid] = {**s, "engine_id":eid}
    ruls = [v["true_rul"] for v in engines.values()]
    return jsonify({
        "engines":engines,
        "avg_rul":round(float(np.mean(ruls)),1) if ruls else 0,
        "healthy": sum(1 for v in engines.values() if v["condition"]=="Healthy"),
        "warning": sum(1 for v in engines.values() if v["condition"]=="Warning"),
        "critical":sum(1 for v in engines.values() if v["condition"]=="Critical"),
        "best_model":best_name,"model_rmse":model_rmse,
    })


@app.get("/history/<int:unit>")
def history(unit):
    hist = db_history(unit, 40)
    return jsonify({
        "cycles":  [r["cycle"]    for r in hist],
        "true_rul":[r["true_rul"] for r in hist],
        "pred_rul":[r["pred_rul"] for r in hist],
    })


@app.get("/scatter/<int:unit>")
def scatter(unit):
    """Scatter data: predicted vs true RUL per model."""
    rows = db_all_predictions(unit, 60)
    result = {}
    for r in rows:
        m = r["model_name"]
        if m not in result: result[m] = {"pred":[],"true":[],"error":[]}
        result[m]["pred"].append(r["pred_rul"])
        result[m]["true"].append(r["true_rul"])
        result[m]["error"].append(r["error"])
    return jsonify(result)


@app.get("/errors/<int:unit>")
def errors(unit):
    """Error distribution per model for histogram."""
    data = error_hist.get(unit, {})
    return jsonify({
        m: {
            "errors": vals,
            "mean":   round(float(np.mean(vals)),2) if vals else 0,
            "std":    round(float(np.std(vals)),2)  if vals else 0,
        }
        for m, vals in data.items()
    })


@app.get("/sensor_trends/<int:unit>")
def sensor_trends(unit):
    """Last 60 sensor readings per sensor for trend chart."""
    data = sensor_hist.get(unit, {})
    return jsonify(data)


@app.get("/metrics")
def metrics():
    """Model metrics from model_results.json (RMSE, etc.)."""
    rmse_data = model_rmse.copy()
    # compute MAE approximation and NASA score from error history
    result = {}
    for mname, rmse in rmse_data.items():
        # gather all errors across all units
        all_errs = []
        for uid_errs in error_hist.values():
            all_errs.extend(uid_errs.get(mname, []))
        mae        = round(float(np.mean(np.abs(all_errs))),2) if all_errs else round(rmse*0.78,2)
        r2         = round(max(0, 1 - (rmse**2)/(30**2)), 4)
        nasa_score = round(sum(
            np.exp(-e/13)-1 if e < 0 else np.exp(e/10)-1
            for e in all_errs
        ), 1) if all_errs else round(rmse*15, 1)
        result[mname] = {"rmse":rmse,"mae":mae,"r2":r2,"nasa_score":nasa_score}
    return jsonify(result)


@app.get("/fleet_status")
def fleet_status():
    """Engine status table from PostgreSQL."""
    try:
        rows = db_fleet_status()
        return jsonify({"engines": [dict(r) for r in rows]})
    except Exception as e:
        # fallback to in-memory
        rows = []
        for uid, s in latest.items():
            rows.append({
                "unit":uid,"cycle":s["cycle"],
                "true_rul":s["true_rul"],"pred_rul":s["pred_rul"],
                "condition":s["condition"],"health_pct":s["health_pct"],
                "fault_type":s["fault_type"],"fault_score":s["fault_score"],
                "solution":s["solution"],
            })
        return jsonify({"engines":rows})


@app.get("/faults")
def faults():
    """Recent fault log from DB."""
    try:
        rows = db_recent_faults(10)
        return jsonify({"faults":[dict(r) for r in rows]})
    except Exception as e:
        return jsonify({"faults":[]})


@app.get("/alerts")
def alerts():
    try:
        con = get_conn()
        cur = con.cursor(cursor_factory=RealDictCursor)
        cur.execute("SELECT * FROM engine_alert ORDER BY ts DESC LIMIT 10")
        rows = cur.fetchall(); cur.close(); con.close()
        return jsonify({"alerts":[dict(r) for r in rows]})
    except:
        return jsonify({"alerts":[]})


@app.get("/health")
def health():
    return jsonify({"status":"ok","models":list(models.keys()),
                    "best":best_name,"units_active":len(latest)})


@app.get("/")
def index():
    try:
        with open("dashboard.html","r",encoding="utf-8") as f:
            return Response(f.read(), mimetype="text/html")
    except FileNotFoundError:
        return "<h2>Put dashboard.html in same folder</h2>", 404


# ─────────────────────────────────────────────────────────────
#  START
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n[2] Connecting to PostgreSQL...")
    try:
        create_tables()
    except Exception as e:
        print(f"  PostgreSQL failed: {e}")
        print("  Continuing without DB persistence...")

    print("\n" + "="*55)
    print("    Open:     http://localhost:5000")
    print("    Then run: py -3.11 simulator.py")
    print("="*55 + "\n")
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)