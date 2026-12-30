import numpy as np
import joblib
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Conv1D, MaxPooling1D
from tensorflow.keras.losses import MeanSquaredError
def build_lstm_model(input_shape):
    model = Sequential([
        LSTM(64, activation="tanh", input_shape=input_shape),
        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss=MeanSquaredError()
    )
    return model

def build_cnn_lstm_model(input_shape):
    model = Sequential([
        Conv1D(64, 3, activation="relu", input_shape=input_shape),
        MaxPooling1D(2),
        LSTM(32),
        Dense(1)
    ])

    model.compile(
        optimizer="adam",
        loss=MeanSquaredError()
    )
    return model
def load_trained_model(model_path):
    return load_model(model_path)
def load_rf_model(model_path):
    return joblib.load(model_path)
def predict_rul_dl(model, seq):
    seq = np.expand_dims(seq, axis=0)
    prediction = model.predict(seq, verbose=0)
    return float(prediction[0][0])

def predict_rul_rf(model, seq):
    seq = seq.reshape(1, -1)
    prediction = model.predict(seq)
    return float(prediction[0])