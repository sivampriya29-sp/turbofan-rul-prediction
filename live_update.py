import time
import numpy as np
from data_handler import load_data, preprocess_data
from model import load_trained_model

WINDOW = 30
MODEL_PATH = "trained_lstm_model.keras"
UPDATE_INTERVAL = 2  

X_train, X_test, rul_test = load_data()
X_train, X_test, scaler, sensor_cols = preprocess_data(X_train, X_test)

model = load_trained_model(MODEL_PATH)

print("Starting Engine Live Simulation...")
print("Press Ctrl+C to stop\n")

try:

    for unit in X_test["unit"].unique():

        unit_df = X_test[X_test["unit"] == unit].sort_values("cycle")

        print(f"\nSimulating Engine Unit: {unit}")

        previous_predictions = []

        # row-by-row cycle simulation
        for idx in range(WINDOW, len(unit_df)):

            current_cycle = unit_df["cycle"].iloc[idx]

            # take last 30 cycles as sequence
            seq = unit_df[sensor_cols].iloc[idx-WINDOW:idx].values
            seq = np.expand_dims(seq, axis=0)

            predicted_rul = float(model.predict(seq, verbose=0)[0][0])

            previous_predictions.append(predicted_rul)
            if len(previous_predictions) > 5:
                previous_predictions.pop(0)

            history = ", ".join([f"{v:.2f}" for v in previous_predictions])

            print(
                f"Unit {unit} | Cycle {current_cycle} "
                f"| Predicted RUL: {predicted_rul:.2f} "
                f"| History: [{history}]"
            )

            time.sleep(UPDATE_INTERVAL)

except KeyboardInterrupt:
    print("\n Simulation stopped.")