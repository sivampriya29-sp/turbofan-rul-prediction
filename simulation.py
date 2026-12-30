import pandas as pd
import numpy as np
import time
import requests
from dotenv import find_dotenv, load_dotenv
import os

# ── Column names — same as your data_handler.py ─────────────
COLUMNS = [
    "unit","cycle","op_setting1","op_setting2","op_setting3",
    "sensor1","sensor2","sensor3","sensor4","sensor5","sensor6",
    "sensor7","sensor8","sensor9","sensor10","sensor11","sensor12",
    "sensor13","sensor14","sensor15","sensor16","sensor17","sensor18",
    "sensor19","sensor20","sensor21","sensor22","sensor23"
]

# ── Useful sensors — same as your data_handler.py ───────────
SENSOR_COLS = [
    "sensor2","sensor3","sensor4","sensor7","sensor8","sensor9",
    "sensor11","sensor12","sensor13","sensor14","sensor15",
    "sensor17","sensor20","sensor21"
]

INGEST_ENDPOINT = "http://127.0.0.1:5000/ingest"

# ── Create .env if missing ───────────────────────────────────
if not os.path.exists(".env"):
    with open(".env","w") as f:
        f.write("INGESTION_INTERVAL=3\n")
    print("[.env] Created → INGESTION_INTERVAL=3")


# ── row_to_payload — same pattern as your reference ─────────
def row_to_payload(row):
    item = {}
    for key in SENSOR_COLS:
        item[key] = float(row[key]) if key in row.index else 0.0

    return {
        "row": item,
        "meta": {
            "row_id":   int(row["row_id"]),
            "unit":     int(row["unit"]),
            "cycle":    int(row["cycle"]),
            "true_rul": float(row["rul"]),
            "time":     time.time(),
        }
    }


# ── Load data ────────────────────────────────────────────────
TRAIN_PATH = os.path.join("data", "train_FD001.txt")

if os.path.exists(TRAIN_PATH):
    print(f"[Data] Loading real NASA data: {TRAIN_PATH}")
    df = pd.read_csv(TRAIN_PATH, sep=r"\s+", header=None, names=COLUMNS)
    df.dropna(axis=1, how="all", inplace=True)
else:
    print("[Data] train_FD001.txt not found → generating synthetic data")
    rows = []
    for uid in range(1, 21):
        n = 200
        for c in range(1, n+1):
            d = c/n
            rows.append({
                "unit":uid,"cycle":c,
                "op_setting1":0,"op_setting2":0,"op_setting3":100,
                "sensor1":518.67,
                "sensor2": round(641+6*d+np.random.normal(0,.5),3),
                "sensor3": round(1590-20*d+np.random.normal(0,2),3),
                "sensor4": round(1408-15*d+np.random.normal(0,2),3),
                "sensor5":14.62,"sensor6":21.61,
                "sensor7": round(554+3*d+np.random.normal(0,.5),3),
                "sensor8": round(2388-50*d+np.random.normal(0,5),3),
                "sensor9": round(9046+100*d+np.random.normal(0,10),3),
                "sensor10":1.3,
                "sensor11":round(47.5+2*d+np.random.normal(0,.3),3),
                "sensor12":round(521+5*d+np.random.normal(0,.5),3),
                "sensor13":round(2388-30*d+np.random.normal(0,5),3),
                "sensor14":round(8138+80*d+np.random.normal(0,10),3),
                "sensor15":round(8.42+np.random.normal(0,.01),3),
                "sensor16":0.03,"sensor17":392,"sensor18":2388,"sensor19":100,
                "sensor20":round(38.9+2*d+np.random.normal(0,.3),3),
                "sensor21":round(23.4-d+np.random.normal(0,.2),3),
            })
    df = pd.DataFrame(rows)

# Compute RUL — same as data_handler.py
max_cycle  = df.groupby("unit")["cycle"].transform("max")
df["rul"]  = (max_cycle - df["cycle"]).clip(upper=125)
df["row_id"] = range(len(df))

print(f"[Data] {len(df)} rows | {df['unit'].nunique()} engines")
print(f"\n{'='*50}")
print(f"  Simulator started")
print(f"  Sending to: {INGEST_ENDPOINT}")
print(f"  Press Ctrl+C to stop")
print(f"{'='*50}\n")

while True:
    for _, row in df.iterrows():

        # reload .env every row
        load_dotenv(find_dotenv(), override=True)
        INGESTION_INTERVAL = int(os.environ.get("INGESTION_INTERVAL","3"))

        payload = row_to_payload(row)
        payload["interval"] = INGESTION_INTERVAL

        # print same as reference
        print("#####", {
            "row_id":   payload["meta"]["row_id"],
            "unit":     payload["meta"]["unit"],
            "cycle":    payload["meta"]["cycle"],
            "true_rul": payload["meta"]["true_rul"],
        })

        try:
            response = requests.post(INGEST_ENDPOINT, json=payload, timeout=10)
            if response.status_code == 200:
                res = response.json()
                print(f"  Row {payload['meta']['row_id']} sent "
                      f"| Unit {payload['meta']['unit']} "
                      f"| Cycle {payload['meta']['cycle']} "
                      f"| TrueRUL {payload['meta']['true_rul']} "
                      f"| PredRUL {res.get('pred_rul','?')} "
                      f"| {res.get('condition','?')}")
            else:
                print(f"  Server error: {response.status_code}")
        except Exception as e:
            print(f"  Error sending data: {e}")

        time.sleep(INGESTION_INTERVAL)