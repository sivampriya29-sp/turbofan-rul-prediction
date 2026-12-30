import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib

COLUMNS = [
    "unit","cycle","op_setting1","op_setting2","op_setting3",
    "sensor1","sensor2","sensor3","sensor4","sensor5","sensor6",
    "sensor7","sensor8","sensor9","sensor10","sensor11","sensor12",
    "sensor13","sensor14","sensor15","sensor16","sensor17","sensor18",
    "sensor19","sensor20","sensor21","sensor22","sensor23"
]

DROP_SENSORS = ["sensor1","sensor5","sensor6","sensor10",
                "sensor16","sensor18","sensor19"]
DROP_OPS     = ["op_setting1","op_setting2","op_setting3"]
WINDOW  = 30      
MAX_RUL = 125 

SENSOR_COLS = [
    "sensor2","sensor3","sensor4","sensor7","sensor8","sensor9",
    "sensor11","sensor12","sensor13","sensor14","sensor15",
    "sensor17","sensor20","sensor21"
]

WINDOW  = 30
MAX_RUL = 125

def load_data():
    """
    Load train_FD001.txt, test_FD001.txt, RUL_FD001.txt
    Falls back to synthetic data if files not found.
    """
    train_path = os.path.join("data","train_FD001.txt")
    test_path  = os.path.join("data","test_FD001.txt")
    rul_path   = os.path.join("data","RUL_FD001.txt")

    if os.path.exists(train_path):
        print("[data_handler] Loading real NASA C-MAPSS data...")
        X_train = pd.read_csv(train_path, sep=r"\s+", names=COLUMNS, header=None)
        X_test  = pd.read_csv(test_path,  sep=r"\s+", names=COLUMNS, header=None)
        rul_test= pd.read_csv(rul_path,   sep=r"\s+",
                              names=["RUL","dummy"], header=None).drop(columns=["dummy"])
        print(f"  Train: {len(X_train)} rows | "
              f"Test: {len(X_test)} rows | "
              f"Engines: {X_train['unit'].nunique()}")
        return X_train, X_test, rul_test

    else:
        print("[data_handler] Real data not found → generating synthetic data")
        print("  Put train_FD001.txt in data/ folder for real NASA data")
        return _make_synthetic()


def _make_synthetic():
    """Fallback: generate realistic C-MAPSS-like data."""
    np.random.seed(42)
    train_rows, test_rows, rul_vals = [], [], []

    for uid in range(1, 101):
        n = np.random.randint(150, 300)
        for c in range(1, n+1):
            d = c/n
            train_rows.append(_sensor_row(uid, c, d))

    for uid in range(1, 51):
        n   = np.random.randint(150, 300)
        cut = np.random.randint(n//2, n)
        rul_vals.append(n - cut)
        for c in range(1, cut+1):
            d = c/n
            test_rows.append(_sensor_row(uid, c, d))

    X_train = pd.DataFrame(train_rows)
    X_test  = pd.DataFrame(test_rows)
    rul_test= pd.DataFrame({"RUL": rul_vals})

    # add dummy columns so shape matches real data
    for col in COLUMNS:
        if col not in X_train.columns:
            X_train[col] = 0.0
            X_test[col]  = 0.0

    print(f"  Train: {len(X_train)} rows | "
          f"Test: {len(X_test)} rows | "
          f"Engines: {X_train['unit'].nunique()}")
    return X_train, X_test, rul_test


def _sensor_row(uid, c, d):
    return {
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
        "sensor22":np.nan,"sensor23":np.nan,
    }

def preprocess_data(X_train, X_test):
    """
    Clean + add RUL label + drop useless sensors + normalize.
    Returns: X_train, X_test, scaler, sensor_cols
    """
    # Drop all-null columns
    X_train = X_train.dropna(axis=1, how="all")
    X_test  = X_test.dropna(axis=1, how="all")

    # Add RUL column to training data
    max_cycle       = X_train.groupby("unit")["cycle"].max()
    X_train         = X_train.merge(max_cycle.rename("max_cycle"), on="unit")
    X_train["RUL"]  = X_train["max_cycle"] - X_train["cycle"]
    X_train.drop(columns=["max_cycle"], inplace=True)
    X_train["RUL"]  = X_train["RUL"].clip(upper=MAX_RUL)

    # Drop useless sensors + op settings
    X_train.drop(columns=DROP_SENSORS, errors="ignore", inplace=True)
    X_test.drop( columns=DROP_SENSORS, errors="ignore", inplace=True)
    X_train.drop(columns=DROP_OPS,     errors="ignore", inplace=True)
    X_test.drop( columns=DROP_OPS,     errors="ignore", inplace=True)

    # Get actual sensor columns present
    sensor_cols = [c for c in SENSOR_COLS if c in X_train.columns]

    # Normalize
    scaler = StandardScaler()
    X_train[sensor_cols] = scaler.fit_transform(X_train[sensor_cols])
    X_test[sensor_cols]  = scaler.transform(X_test[sensor_cols])

    # Save scaler for use in app.py
    joblib.dump(scaler, "scaler.pkl")

    print(f"[data_handler] Preprocessed: {len(sensor_cols)} sensors | "
          f"RUL range 0-{MAX_RUL}")
    return X_train, X_test, scaler, sensor_cols


# ─────────────────────────────────────────────────────────
#  BUILD SEQUENCES  (sliding window)
# ─────────────────────────────────────────────────────────
def create_sequences(df, window, features):
    """Build (X, y) sequences using sliding window per engine."""
    X, y = [], []
    for unit in df["unit"].unique():
        unit_df = df[df["unit"]==unit].sort_values("cycle")
        for i in range(len(unit_df) - window):
            X.append(unit_df[features].iloc[i:i+window].values)
            y.append(unit_df["RUL"].iloc[i+window])
    return np.array(X), np.array(y)


def prepare_sequences(X_train, X_test, window, sensor_cols):
    """Build train sequences + test sequences."""
    X_seq, y_seq = create_sequences(X_train, window, sensor_cols)

    # Test: last `window` rows per engine
    X_test_seq = []
    for unit in X_test["unit"].unique():
        unit_df = X_test[X_test["unit"]==unit].sort_values("cycle")
        seq = unit_df[sensor_cols].iloc[-window:].values
        if len(seq) == window:
            X_test_seq.append(seq)

    print(f"[data_handler] Sequences: X_train={X_seq.shape} | "
          f"X_test={len(X_test_seq)} samples")
    return X_seq, y_seq, np.array(X_test_seq)


def get_latest_window(X_test, unit, window, sensor_cols):
    """Get the last `window` cycles for a specific engine unit."""
    unit_df = X_test[X_test["unit"]==unit].sort_values("cycle")
    if len(unit_df) < window:
        return None
    return unit_df[sensor_cols].iloc[-window:].values


if __name__ == "__main__":
    X_train, X_test, rul_test = load_data()
    X_train, X_test, scaler, sensor_cols = preprocess_data(X_train, X_test)
    X_seq, y_seq, X_test_seq = prepare_sequences(X_train, X_test, WINDOW, sensor_cols)
    print("data_handler.py OK ")