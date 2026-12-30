import numpy as np
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Conv1D, MaxPooling1D, Dropout
from tensorflow.keras.losses import MeanSquaredError
from tensorflow.keras.callbacks import EarlyStopping

from data_handler import (
    load_data,
    preprocess_data,
    prepare_sequences,
    WINDOW
)

EPOCHS     = 20
BATCH_SIZE = 256

print("  STEP 1 — Loading & Preprocessing Data")

X_train, X_test, rul_test          = load_data()
X_train, X_test, scaler, sensor_cols = preprocess_data(X_train, X_test)

print("  STEP 2 — Building Sequences")

X_seq, y_seq, _ = prepare_sequences(X_train, X_test, WINDOW, sensor_cols)

X_tr, X_val, y_tr, y_val = train_test_split(
    X_seq, y_seq, test_size=0.2, random_state=42
)
print(f"  Train: {X_tr.shape} | Val: {X_val.shape}")

n_features = len(sensor_cols)
results    = {}

print("  STEP 3 — Training LSTM")

lstm_model = Sequential([
    LSTM(64, activation="tanh", input_shape=(WINDOW, n_features)),
    Dropout(0.2),
    Dense(32, activation="relu"),
    Dense(1)
])
lstm_model.compile(optimizer="adam", loss=MeanSquaredError())
lstm_model.summary()

lstm_model.fit(
    X_tr, y_tr,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=1,
    callbacks=[EarlyStopping(patience=5, restore_best_weights=True)]
)

lstm_pred   = lstm_model.predict(X_val, verbose=0)
lstm_rmse   = float(np.sqrt(mean_squared_error(y_val, lstm_pred)))
results["LSTM"] = lstm_rmse
lstm_model.save("trained_lstm_model.keras")
print(f"  LSTM RMSE: {lstm_rmse:.2f}  → saved trained_lstm_model.keras")

print("  STEP 4 — Training CNN-LSTM")


cnn_model = Sequential([
    Conv1D(64, 3, activation="relu", input_shape=(WINDOW, n_features)),
    MaxPooling1D(2),
    LSTM(32),
    Dropout(0.2),
    Dense(1)
])
cnn_model.compile(optimizer="adam", loss=MeanSquaredError())
cnn_model.summary()

cnn_model.fit(
    X_tr, y_tr,
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=1,
    callbacks=[EarlyStopping(patience=5, restore_best_weights=True)]
)

cnn_pred          = cnn_model.predict(X_val, verbose=0)
cnn_rmse          = float(np.sqrt(mean_squared_error(y_val, cnn_pred)))
results["CNN_LSTM"] = cnn_rmse
cnn_model.save("trained_cnn_lstm_model.keras")
print(f"  CNN-LSTM RMSE: {cnn_rmse:.2f}  → saved trained_cnn_lstm_model.keras")

print("  STEP 5 — Training Random Forest")

X_tr_rf  = X_tr.reshape(X_tr.shape[0], -1)
X_val_rf = X_val.reshape(X_val.shape[0], -1)

rf_model = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_tr_rf, y_tr)

rf_pred               = rf_model.predict(X_val_rf)
rf_rmse               = float(np.sqrt(mean_squared_error(y_val, rf_pred)))
results["RandomForest"] = rf_rmse

import joblib
joblib.dump(rf_model, "trained_rf_model.pkl")
print(f"  RandomForest RMSE: {rf_rmse:.2f}  → saved trained_rf_model.pkl")

print("\n" + "="*50)
print("  MODEL COMPARISON")
print("="*50)

best_model = min(results, key=results.get)
for name, rmse in results.items():
    marker = " ← BEST" if name == best_model else ""
    print(f"  {name:<15} RMSE = {rmse:.2f}{marker}")

# Save results so app.py knows which model is best
with open("model_results.json","w") as f:
    json.dump(results, f, indent=2)

print(f"\n  Best Model : {best_model}")
print(f"  RMSE       : {results[best_model]:.2f}")
print("\n  Saved: model_results.json ")
print("\n" + "="*50)
print("  Training complete!")
print("  Now run:  py -3.11 app.py")
print("="*50)