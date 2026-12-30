from data_handler import load_data, preprocess_data, get_latest_engine_sequence
from model import (
    load_trained_model,
    load_rf_model,
    predict_rul_dl,
    predict_rul_rf
)

WINDOW = 30
LSTM_PATH = "trained_lstm_model.keras"
CNN_LSTM_PATH = "trained_cnn_lstm_model.keras"
RF_PATH = "trained_rf_model.pkl"
model_rmse = {
    "LSTM": 18.4,
    "CNN_LSTM": 15.9,
    "RandomForest": 21.2
}
X_train, X_test, rul_test = load_data()
X_train, X_test, scaler, sensor_cols = preprocess_data(X_train, X_test)

sequence = get_latest_engine_sequence(X_test, WINDOW, sensor_cols)

if sequence is None:
    print("Engine has fewer cycles than window size.")
    exit()
lstm_model = load_trained_model(LSTM_PATH)
cnn_lstm_model = load_trained_model(CNN_LSTM_PATH)
rf_model = load_rf_model(RF_PATH)
predictions = {
    "LSTM": predict_rul_dl(lstm_model, sequence),
    "CNN_LSTM": predict_rul_dl(cnn_lstm_model, sequence),
    "RandomForest": predict_rul_rf(rf_model, sequence)
}
print("\n RUL Predictions")
print("-" * 30)
for model, rul in predictions.items():
    print(f"{model:15s}: {rul:.2f} cycles")
best_model = min(model_rmse, key=model_rmse.get)

print("\n Best Model Based on RMSE")
print("-" * 30)
print(f"Model       : {best_model}")
print(f"RMSE        : {model_rmse[best_model]}")
print(f"Predicted RUL: {predictions[best_model]:.2f} cycles")    #predict.py 